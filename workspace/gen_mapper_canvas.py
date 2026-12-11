#!/usr/bin/env python3
"""Generate mapper-style canvas with embedded cluster data."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "workspace/data/mapper_viz_data.json").read_text(encoding="utf-8"))
data_js = json.dumps(data, separators=(",", ":"))

CANVAS = r'''import {
  BarChart,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  Row,
  Select,
  Stack,
  Stat,
  Table,
  Text,
  colorPalette,
  useCanvasState,
  useHostTheme,
} from "cursor/canvas";

const DATA = __DATA__;

type Point = { id: string; c: number; x: number; y: number; d: string; p: string };

function clusterColor(id: number): string {
  return colorPalette[id % colorPalette.length];
}

function Scatter({
  points,
  width,
  height,
  pad,
  theme,
}: {
  points: Point[];
  width: number;
  height: number;
  pad: number;
  theme: ReturnType<typeof useHostTheme>;
}) {
  if (!points.length) return null;
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const xmin = Math.min(...xs);
  const xmax = Math.max(...xs);
  const ymin = Math.min(...ys);
  const ymax = Math.max(...ys);
  const sx = (x: number) => pad + ((x - xmin) / (xmax - xmin || 1)) * (width - 2 * pad);
  const sy = (y: number) => height - pad - ((y - ymin) / (ymax - ymin || 1)) * (height - 2 * pad);
  return (
    <svg
      width={width}
      height={height}
      style={{
        display: "block",
        background: theme.bg.editor,
        borderRadius: 6,
        border: `1px solid ${theme.stroke.secondary}`,
      }}
    >
      <text x={pad} y={16} fill={theme.text.tertiary} fontSize={11}>
        PCA dim 1 (style_vec[0])
      </text>
      <text x={width - pad - 130} y={height - 8} fill={theme.text.tertiary} fontSize={11}>
        PCA dim 2 (style_vec[1])
      </text>
      {points.map((p, i) => (
        <circle
          key={i}
          cx={sx(p.x)}
          cy={sy(p.y)}
          r={p.d ? 5 : 3}
          fill={clusterColor(p.c)}
          opacity={p.d ? 0.95 : 0.45}
          stroke={p.d ? theme.text.primary : "none"}
          strokeWidth={p.d ? 1.2 : 0}
        />
      ))}
    </svg>
  );
}

export default function MapperStyleClusters() {
  const theme = useHostTheme();
  const [clusterFilter, setClusterFilter] = useCanvasState<string>("cluster", "all");
  const [designerFilter, setDesignerFilter] = useCanvasState<string>("designer", "all");

  const designerOptions = ["all", ...DATA.designers.map((d) => d.name)];
  const clusterOptions = ["all", ...DATA.clusters.map((c) => String(c.id))];

  let points: Point[] = DATA.points;
  if (clusterFilter !== "all") points = points.filter((p) => p.c === Number(clusterFilter));
  if (designerFilter !== "all") points = points.filter((p) => p.d === designerFilter);

  const kuboken = DATA.designers.find((d) => d.name === "Kuboken");

  const designerRows = DATA.designers.map((d) => ({
    designer: d.name,
    n: String(d.n),
    cluster: String(d.cluster),
    purity: `${(d.purity * 100).toFixed(1)}%`,
  }));

  return (
    <Stack gap={16} style={{ padding: 16, maxWidth: 1100 }}>
      <H1>Mapper style clusters</H1>
      <Text tone="secondary">
        chart_fingerprint_v2 · 2602 songs · PCA dims 0–1 · demean by pack
      </Text>

      <Grid columns={4} gap={12}>
        <Stat label="Clusters" value="12" />
        <Stat label="Labeled songs" value="41" />
        <Stat
          label="Kuboken purity"
          value={kuboken ? `${(kuboken.purity * 100).toFixed(0)}%` : "—"}
          tone="success"
        />
        <Stat label="Macro purity (n≥3)" value="54%" tone="info" />
      </Grid>

      <Card>
        <CardHeader
          title="2D style projection"
          subtitle="Large dots = NOTESDESIGNER label · Source: chart_style.jsonl"
        />
        <CardBody>
          <Row gap={12} style={{ marginBottom: 12, flexWrap: "wrap" }}>
            <Select
              label="Cluster"
              value={clusterFilter}
              onChange={setClusterFilter}
              options={clusterOptions.map((c) => ({
                value: c,
                label: c === "all" ? "All clusters" : `Cluster ${c}`,
              }))}
            />
            <Select
              label="Designer"
              value={designerFilter}
              onChange={setDesignerFilter}
              options={designerOptions.map((d) => ({
                value: d,
                label: d === "all" ? "All songs" : d,
              }))}
            />
            <Text tone="tertiary">Showing {points.length} points</Text>
          </Row>
          <Scatter points={points} width={960} height={420} pad={36} theme={theme} />
        </CardBody>
      </Card>

      <Grid columns={2} gap={16}>
        <Card>
          <CardHeader title="Cluster sizes" subtitle="Songs per cluster (Normal difficulty)" />
          <CardBody>
            <BarChart
              categories={DATA.clusters.map((c) => `C${c.id}`)}
              series={[{ name: "songs", data: DATA.clusters.map((c) => c.n) }]}
              height={220}
            />
          </CardBody>
        </Card>
        <Card>
          <CardHeader title="Designer purity" subtitle="Does top cluster match mapper?" />
          <CardBody>
            <Table
              columns={[
                { key: "designer", header: "Designer" },
                { key: "n", header: "n", align: "right" },
                { key: "cluster", header: "Cluster", align: "right" },
                { key: "purity", header: "Purity", align: "right" },
              ]}
              rows={designerRows}
            />
          </CardBody>
        </Card>
      </Grid>

      <Card>
        <CardHeader title="Legend" />
        <CardBody>
          <Row gap={8} style={{ flexWrap: "wrap" }}>
            {DATA.clusters.map((c) => (
              <Row key={c.id} gap={6} style={{ alignItems: "center" }}>
                <span
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: 2,
                    background: clusterColor(c.id),
                    display: "inline-block",
                  }}
                />
                <Text size="sm">
                  C{c.id} ({c.n})
                </Text>
              </Row>
            ))}
          </Row>
        </CardBody>
      </Card>
    </Stack>
  );
}
'''

out = CANVAS.replace("__DATA__", data_js)
dest = Path(r"C:\Users\EliotByte\.cursor\projects\c-eliotbyte-taiko\canvases\mapper-style-clusters.canvas.tsx")
dest.write_text(out, encoding="utf-8")
print(f"Wrote {dest} ({len(out)} bytes)")
