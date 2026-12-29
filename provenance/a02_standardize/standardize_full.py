"""Stream the Trash release into the existing joint sample contract."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from g1_failure.validation import validate


def matrix(table, name):
    return np.stack(table[name].to_pylist()).astype(float)


def part(name):
    return next(
        group for group, terms in {
            "fingers": ["_hand_"], "wrist": ["wrist"], "arm": ["shoulder", "elbow"],
            "trunk": ["waist"], "legs": ["hip", "knee", "ankle"],
        }.items() if any(term in name for term in terms)
    )


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raw, scale, out = map(Path, sys.argv[1:])
    info = json.loads((raw / "meta/info.json").read_text())
    pin = json.loads((scale / "schema_probe_full.json").read_text())
    inventory = json.loads((scale / "download_inventory.json").read_text())
    download_rows = inventory if isinstance(inventory, list) else inventory["files"]
    expected_hash = {
        row.get("relative_path", row.get("path")): row["sha256"] for row in download_rows
    }
    names = info["features"]["observation.state"]["names"]
    rate = info["fps"]
    assert names == info["features"]["action.wbc"]["names"]
    assert len(set(names)) == len(names) == 43 and rate == 50
    config = {
        "rate_hz": rate, "raw_position": "observation.state", "raw_target": "action.wbc",
        "timestamp_s": "published episode-relative timestamp",
        "frame_time_s": "frame_index / 50; stored in separate frame companion",
        "sensor_acquisition_time_and_delay": "UNKNOWN",
        "unit": "rad assumed from upstream interface; release exporter unconfirmed",
        "alternative_unit_multiplier_deg_to_rad": float(np.pi / 180),
        "derivative": "numpy.gradient on source time, central interior, one-sided ends",
        "filter": "none", "acceleration": "second gradient; separate frame companion",
        "velocity_outlier_rule": "per episode and joint absolute velocity > median + 6*1.4826*MAD, positive MAD only; retained",
        "eef": "14 component wrist pose separately in source; never mapped as joint angle",
        "torque": "not provided; null", "episode_boundaries": "no derivative crosses episode",
        "regions": {name: part(name) for name in names},
        "schema": "0.1.0 DRAFT joint-sample strict projection",
        "source_revision": pin.get("revision", pin.get("dataset_revision", "see prior probe")),
    }
    (out / "preprocessing_config.json").write_text(json.dumps(config, indent=2))
    schema = pa.schema([
        ("episode_id", pa.string()), ("timestamp_s", pa.float64()), ("joint_id", pa.string()),
        ("position_rad", pa.float64()), ("velocity_rad_s", pa.float64()),
        ("target_rad", pa.float64()), ("torque_nm", pa.float64()), ("validity", pa.string()),
    ], metadata={b"unit_basis": config["unit"].encode(), b"timestamp_basis": config["timestamp_s"].encode()})
    companion = pa.schema([
        ("episode_index", pa.int16()), ("frame_index", pa.int32()), ("frame_time_s", pa.float64()),
        ("source_timestamp_s", pa.float64()), ("derived_acceleration", pa.list_(pa.float64(), 43)),
        ("velocity_outlier", pa.list_(pa.bool_(), 43)),
    ], metadata={b"vector_order": json.dumps(names).encode(), b"unit_basis": config["unit"].encode()})
    plan = list(csv.DictReader((scale / "joint_mapping.csv").open()))
    assert [row["joint_id"] for row in plan] == names
    episodes = [json.loads(line) for line in (raw / "meta/episodes.jsonl").read_text().splitlines()]
    assert [row["episode_index"] for row in episodes] == list(range(118))
    manifest = []
    with (
        pq.ParquetWriter(out / "standardized_joint_series.parquet", schema, compression="zstd") as writer,
        pq.ParquetWriter(out / "frame_derivatives.parquet", companion, compression="zstd") as extra,
    ):
        for record in episodes:
            i = record["episode_index"]
            filename = f"data/chunk-000/episode_{i:06d}.parquet"
            path = raw / filename
            digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
            assert digest == expected_hash[filename], filename
            table = pq.read_table(path)
            ts = table["timestamp"].to_numpy().astype(float)
            frame = table["frame_index"].to_numpy()
            n = len(frame)
            assert n == record["length"] and np.array_equal(frame, np.arange(n))
            assert np.all(table["episode_index"].to_numpy() == i) and np.all(np.diff(ts) > 0)
            q = matrix(table, "observation.state")
            u = matrix(table, "action.wbc")
            pose = matrix(table, "observation.eef_state")
            assert q.shape == u.shape == (n, 43)
            assert np.isfinite(q).all() and np.isfinite(u).all()
            assert pose.shape == (n, 14) and np.isfinite(pose).all()
            v = np.gradient(q, ts, axis=0, edge_order=1)
            a = np.gradient(v, ts, axis=0, edge_order=1)
            abs_v = np.abs(v)
            median = np.median(abs_v, axis=0)
            mad = np.median(np.abs(abs_v - median), axis=0)
            flagged = (mad > 0) & (abs_v > median + 6 * 1.4826 * mad)
            result = pa.Table.from_arrays([
                pa.array(np.repeat(str(i), n * 43)), pa.array(np.repeat(ts, 43)),
                pa.array(names * n), pa.array(q.ravel()), pa.array(v.ravel()),
                pa.array(u.ravel()), pa.nulls(n * 43, pa.float64()), pa.array(["VALID"] * (n * 43)),
            ], schema=schema)
            validate("joint-sample", result.slice(0, 1).to_pylist()[0])
            validate("joint-sample", result.slice(len(result) - 1, 1).to_pylist()[0])
            writer.write_table(result, row_group_size=n * 43)
            extra.write_table(pa.Table.from_arrays([
                pa.array(np.full(n, i, dtype=np.int16)), pa.array(frame, type=pa.int32()),
                pa.array(frame / rate), pa.array(ts),
                pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), 43),
                pa.FixedSizeListArray.from_arrays(pa.array(flagged.ravel()), 43),
            ], schema=companion))
            manifest.append(dict(
                episode_id=i, source=filename, sha256=digest, frames=n, joint_rows=n * 43,
                timestamp_first=ts[0], timestamp_last=ts[-1], median_period_s=np.median(np.diff(ts)),
                max_frame_grid_error_s=np.max(np.abs(ts - frame / rate)), duplicate_frames=0,
                missing_position=0, missing_target=0, missing_wrist_pose=0, velocity_flags=int(flagged.sum()),
                source_angles_unit_status="RAD_ASSUMED", cohort="reference" if i < 81 else "induced",
                status="PASS",
            ))
    save_csv(out / "standardized_episode_manifest.csv", manifest)
    check = pq.ParquetFile(out / "standardized_joint_series.parquet")
    total = sum(row["frames"] for row in manifest)
    assert total == info["total_frames"] and check.metadata.num_rows == total * len(names)
    assert check.num_row_groups == len(manifest) and check.schema_arrow.equals(schema, check_metadata=True)
    (out / "preprocessing_validation.json").write_text(json.dumps(dict(
        episodes=len(manifest), failed=0, frames=total, joint_count=len(names),
        joint_rows=check.metadata.num_rows, contract_sample_checks=2 * len(manifest),
        duplicate_frames=0, missing_in_position_target_wrist_pose=0, missing_torque_by_design=total*43,
        velocity_flags=sum(row["velocity_flags"] for row in manifest),
        max_frame_grid_error_s=max(row["max_frame_grid_error_s"] for row in manifest),
        unit_status=config["unit"], time_delay=config["sensor_acquisition_time_and_delay"],
        parquet_bytes=(out / "standardized_joint_series.parquet").stat().st_size,
        frame_companion_bytes=(out / "frame_derivatives.parquet").stat().st_size,
    ), indent=2))
