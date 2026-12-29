// A04 graph-feature GEXF -> Gephi Toolkit Preview exports (visualisation only, no new statistics).
//
// Opens every <run>/gexf/*.gexf with the Gephi Toolkit, keeps the stored coordinates, node colours
// and node sizes (no layout is run), colours edges by sign (group graphs: attribute r; difference
// graph: attribute t), and exports SVG and PDF, then PNG. For the difference graph it also exports a
// copy keeping only the |t| > 3.0 pairs (the NBS primary threshold). Writes into a new
// <run>/viz_gephi/ folder (refuses an existing one) with manifest.json: Gephi Toolkit jar and its
// SHA-256, Java version, preview settings, input and output SHA-256, and any export that failed.
//
// Run (single-file source launch, no compiled classes kept):
//   java -Djava.awt.headless=true -cp <gephi-toolkit-all.jar> \
//     scripts/gephi/GephiPreviewExport.java <run_dir> <gephi-toolkit-all.jar> [out_folder] [formats]
// out_folder defaults to viz_gephi, formats to svg,pdf,png (e.g. "viz_gephi_png png" for a PNG-only
// export on a display, run without -Djava.awt.headless=true).
// The jar lives outside the repository and is never committed.

import java.awt.Color;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;
import org.gephi.graph.api.Edge;
import org.gephi.graph.api.GraphController;
import org.gephi.graph.api.UndirectedGraph;
import org.gephi.io.exporter.api.ExportController;
import org.gephi.io.exporter.preview.PNGExporter;
import org.gephi.io.importer.api.Container;
import org.gephi.io.importer.api.EdgeDirectionDefault;
import org.gephi.io.importer.api.ImportController;
import org.gephi.io.processor.plugin.DefaultProcessor;
import org.gephi.preview.api.PreviewController;
import org.gephi.preview.api.PreviewModel;
import org.gephi.preview.api.PreviewProperty;
import org.gephi.preview.types.EdgeColor;
import org.gephi.project.api.ProjectController;
import org.gephi.project.api.Workspace;
import org.openide.util.Lookup;

public class GephiPreviewExport {
    static final double NBS_THRESHOLD = 3.0;
    static final Color POS = new Color(0xc0, 0x39, 0x2b);
    static final Color NEG = new Color(0x2c, 0x6f, 0xbb);
    static final int PNG_SIZE = 3000;
    static final String[][] SETTINGS = {
        {"layout", "none (GEXF viz:position kept)"},
        {"node colour and size", "GEXF viz:color and viz:size"},
        {"edge colour", "sign of r (group graphs) or t (difference graph): + #c0392b, - #2c6fbb"},
        {"edge thickness", "Weight from GEXF (|r| or |t|), rescaled 0.2-6"},
        {"edge opacity", "60"},
        {"edge curved", "false"},
        {"node labels", "shown, Arial 10, not proportional"},
        {"nbs copy", "difference graph with |t| > 3.0 edges only"},
        {"png", PNG_SIZE + " x " + PNG_SIZE + " px, margin 4"},
    };

    static String sha256(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        return HexFormat.of().formatHex(md.digest(Files.readAllBytes(f.toPath())));
    }

    static String q(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ") + "\"";
    }

    static Workspace open(File gexf) throws Exception {
        ProjectController pc = Lookup.getDefault().lookup(ProjectController.class);
        pc.newProject();
        Workspace ws = pc.getCurrentWorkspace();
        ImportController ic = Lookup.getDefault().lookup(ImportController.class);
        Container c = ic.importFile(gexf);
        c.getLoader().setEdgeDefault(EdgeDirectionDefault.UNDIRECTED);
        ic.process(c, new DefaultProcessor(), ws);
        return ws;
    }

    static int[] style(Workspace ws, boolean difference, boolean nbsOnly) {
        UndirectedGraph g = Lookup.getDefault().lookup(GraphController.class).getGraphModel(ws).getUndirectedGraph();
        String key = difference ? "t" : "r";
        // a graph without the signed attribute (e.g. the window-similarity graph) keeps the GEXF
        // edge colours and all its edges
        boolean signed = g.getModel().getEdgeTable().hasColumn(key);
        List<Edge> drop = new ArrayList<>();
        for (Edge e : g.getEdges().toArray()) {
            if (!signed) {
                continue;
            }
            double v = ((Number) e.getAttribute(key)).doubleValue();
            if (nbsOnly && Math.abs(v) <= NBS_THRESHOLD) {
                drop.add(e);
                continue;
            }
            e.setColor(v > 0 ? POS : NEG);
        }
        for (Edge e : drop) {
            g.removeEdge(e);
        }
        PreviewModel m = Lookup.getDefault().lookup(PreviewController.class).getModel(ws);
        m.getProperties().putValue(PreviewProperty.SHOW_NODE_LABELS, Boolean.TRUE);
        m.getProperties().putValue(PreviewProperty.NODE_LABEL_PROPORTIONAL_SIZE, Boolean.FALSE);
        m.getProperties().putValue(PreviewProperty.NODE_LABEL_FONT, new java.awt.Font("Arial", java.awt.Font.PLAIN, 10));
        m.getProperties().putValue(PreviewProperty.EDGE_COLOR, new EdgeColor(EdgeColor.Mode.ORIGINAL));
        m.getProperties().putValue(PreviewProperty.EDGE_CURVED, Boolean.FALSE);
        m.getProperties().putValue(PreviewProperty.EDGE_OPACITY, 60f);
        m.getProperties().putValue(PreviewProperty.EDGE_RESCALE_WEIGHT, Boolean.TRUE);
        m.getProperties().putValue(PreviewProperty.EDGE_RESCALE_WEIGHT_MIN, 0.2f);
        m.getProperties().putValue(PreviewProperty.EDGE_RESCALE_WEIGHT_MAX, 6f);
        return new int[] {g.getNodeCount(), g.getEdgeCount()};
    }

    public static void main(String[] args) throws Exception {
        File run = new File(args[0]);
        File jar = new File(args[1]);
        String outName = args.length > 2 ? args[2] : "viz_gephi";
        String[] formats = (args.length > 3 ? args[3] : "svg,pdf,png").split(",");
        File out = new File(run, outName);
        if (!out.mkdir()) {
            throw new IllegalStateException(outName + " exists or cannot be made: never overwrite");
        }
        File[] inputs = new File(run, "gexf").listFiles((d, n) -> n.endsWith(".gexf"));
        Arrays.sort(inputs);
        ExportController ec = Lookup.getDefault().lookup(ExportController.class);
        List<File> written = new ArrayList<>();
        List<String> failed = new ArrayList<>();
        List<String> graphs = new ArrayList<>();
        for (File gexf : inputs) {
            String base = gexf.getName().replace(".gexf", "");
            boolean difference = base.contains("minus");
            for (boolean nbsOnly : difference ? new boolean[] {false, true} : new boolean[] {false}) {
                String stem = base + (nbsOnly ? "_nbs_t3" : "");
                Workspace ws = open(gexf);
                int[] counts = style(ws, difference, nbsOnly);
                graphs.add("{\"figure\": " + q(stem) + ", \"nodes\": " + counts[0] + ", \"edges\": " + counts[1] + "}");
                for (String ext : formats) {
                    File f = new File(out, stem + "." + ext);
                    if (f.exists()) {
                        throw new IllegalStateException("exists: " + f);
                    }
                    try {
                        if (ext.equals("png")) {
                            PNGExporter png = (PNGExporter) ec.getExporter("png");
                            png.setWidth(PNG_SIZE);
                            png.setHeight(PNG_SIZE);
                            png.setMargin(4);
                            png.setWorkspace(ws);
                            ec.exportFile(f, png);
                        } else {
                            ec.exportFile(f, ws);
                        }
                        written.add(f);
                    } catch (Throwable t) {
                        failed.add("{\"file\": " + q(f.getName()) + ", \"error\": " + q(t.toString()) + "}");
                        f.delete();  // a partial file this program just created
                    }
                }
                System.out.println(stem + " nodes=" + counts[0] + " edges=" + counts[1]);
            }
        }
        StringBuilder sb = new StringBuilder("{\n");
        sb.append("  \"purpose\": \"Gephi Toolkit Preview export of existing GEXF files; no layout, no new statistics\",\n");
        sb.append("  \"program\": \"scripts/gephi/GephiPreviewExport.java\",\n");
        sb.append("  \"gephi_toolkit_jar\": " + q(jar.getName()) + ",\n");
        sb.append("  \"gephi_toolkit_jar_sha256\": " + q(sha256(jar)) + ",\n");
        sb.append("  \"java_version\": " + q(System.getProperty("java.version")) + ",\n");
        sb.append("  \"formats\": " + q(String.join(",", formats)) + ",\n");
        sb.append("  \"display\": " + q(String.valueOf(System.getenv("DISPLAY"))) + ",\n");
        sb.append("  \"headless\": " + q(String.valueOf(java.awt.GraphicsEnvironment.isHeadless())) + ",\n");
        sb.append("  \"settings\": {");
        for (int i = 0; i < SETTINGS.length; i++) {
            sb.append(i == 0 ? "\n" : ",\n").append("    " + q(SETTINGS[i][0]) + ": " + q(SETTINGS[i][1]));
        }
        sb.append("\n  },\n  \"graphs\": [" + String.join(", ", graphs) + "],\n");
        sb.append("  \"inputs\": [");
        for (int i = 0; i < inputs.length; i++) {
            sb.append(i == 0 ? "\n" : ",\n").append("    {\"path\": " + q("gexf/" + inputs[i].getName()) + ", \"sha256\": " + q(sha256(inputs[i])) + "}");
        }
        sb.append("\n  ],\n  \"outputs\": [");
        for (int i = 0; i < written.size(); i++) {
            File f = written.get(i);
            sb.append(i == 0 ? "\n" : ",\n").append("    {\"path\": " + q(outName + "/" + f.getName()) + ", \"sha256\": " + q(sha256(f)) + "}");
        }
        sb.append("\n  ],\n  \"failed\": [" + String.join(", ", failed) + "]\n}\n");
        File manifest = new File(out, "manifest.json");
        Files.writeString(manifest.toPath(), sb.toString(), StandardCharsets.UTF_8, java.nio.file.StandardOpenOption.CREATE_NEW);
        System.out.println("written " + written.size() + " failed " + failed.size());
        System.exit(0);
    }
}
