// WebGL/WebGPU network renderer built on PixiJS v8. The network is drawn as a
// couple of GPU primitives (line-list / point-list), so it scales to very large
// edge counts. Positions are supplied in clip space.
//
// Two renderers are exported:
//   - createRenderer: per-vertex RGBA colors (used for the static grid previews)
//   - createCongestionRenderer: caller-updated geometry + per-vertex congestion
//     for two bracketing time-steps, with colors interpolated on the GPU via
//     `uFrac`.

import {
  Application,
  Buffer,
  BufferUsage,
  Geometry,
  GlProgram,
  GpuProgram,
  Mesh,
  Shader,
  UniformGroup,
  type MeshGeometry,
} from "pixi.js";

function glsl(source: string): string {
  return `#version 300 es\n${source.trimStart()}`;
}

function destroyApp(app: Application): void {
  const gl = (app.renderer as { gl?: WebGLRenderingContext | WebGL2RenderingContext }).gl;
  const loseContextExt = gl?.getExtension("WEBGL_lose_context") as
    | (WEBGL_lose_context & { loseContext: () => void })
    | null
    | undefined;
  const loseContext = loseContextExt?.loseContext;

  if (loseContextExt) {
    loseContextExt.loseContext = () => {};
  }

  try {
    app.destroy(false, { children: true });
  } finally {
    if (loseContextExt && loseContext) {
      loseContextExt.loseContext = loseContext;
    }
  }
}

// --- Static per-vertex-color program (GLSL ES 3.00, required by Pixi v8) ---
const colorFragment = `
in vec4 vColor;
out vec4 finalColor;
void main(void) {
  finalColor = vec4(vColor.rgb * vColor.a, vColor.a);
}
`;

function colorVertex(pointSize: number): string {
  return `
in vec2 aPosition;
in vec4 aColor;
out vec4 vColor;
void main(void) {
  vColor = aColor;
  gl_PointSize = ${pointSize.toFixed(1)};
  gl_Position = vec4(aPosition, 0.0, 1.0);
}
`;
}

const colorWgsl = `
struct VSOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vertexMain(
  @location(0) aPosition: vec2<f32>,
  @location(1) aColor: vec4<f32>,
) -> VSOutput {
  var out: VSOutput;
  out.position = vec4<f32>(aPosition, 0.0, 1.0);
  out.color = aColor;
  return out;
}

@fragment
fn fragmentMain(in: VSOutput) -> @location(0) vec4<f32> {
  return vec4<f32>(in.color.rgb * in.color.a, in.color.a);
}
`;

export interface NetworkGLRenderer {
  /** Clip-space line vertices (line-list): nLineVerts * 2 components. */
  linePos: Float32Array;
  /** Line vertex colors: nLineVerts * 4 components (rgba 0..1). */
  lineCol: Float32Array;
  /** Clip-space node positions: nodes * 2 components. */
  nodePos: Float32Array;
  draw(): void;
  resize(w: number, h: number, dpr: number): void;
  destroy(): void;
}

export async function createRenderer(
  canvas: HTMLCanvasElement,
  nLineVerts: number,
  nNodes: number,
  w: number,
  h: number,
  dpr: number,
  pointSize: number,
): Promise<NetworkGLRenderer> {
  const app = new Application();
  await app.init({
    canvas,
    width: Math.max(1, w),
    height: Math.max(1, h),
    resolution: dpr,
    autoDensity: false,
    antialias: true,
    background: 0x000000,
    backgroundAlpha: 1,
    autoStart: false,
    preference: "webgl",
  });

  const glProgram = GlProgram.from({ vertex: glsl(colorVertex(pointSize)), fragment: glsl(colorFragment) });
  const gpuProgram = GpuProgram.from({
    vertex: { source: colorWgsl, entryPoint: "vertexMain" },
    fragment: { source: colorWgsl, entryPoint: "fragmentMain" },
  });
  const shader = new Shader({ glProgram, gpuProgram, resources: {} });

  const linePos = new Float32Array(Math.max(1, nLineVerts) * 2);
  const lineCol = new Float32Array(Math.max(1, nLineVerts) * 4);
  const nodePos = new Float32Array(Math.max(1, nNodes) * 2);
  const nodeCol = new Float32Array(Math.max(1, nNodes) * 4);
  for (let i = 0; i < nNodes; i++) {
    nodeCol[i * 4] = 1;
    nodeCol[i * 4 + 1] = 0.6;
    nodeCol[i * 4 + 2] = 0.4;
    nodeCol[i * 4 + 3] = 0.3;
  }

  const usage = BufferUsage.VERTEX | BufferUsage.COPY_DST;
  const linePosBuf = new Buffer({ data: linePos, usage, shrinkToFit: false });
  const lineColBuf = new Buffer({ data: lineCol, usage, shrinkToFit: false });
  const nodePosBuf = new Buffer({ data: nodePos, usage, shrinkToFit: false });
  const nodeColBuf = new Buffer({ data: nodeCol, usage, shrinkToFit: false });

  const lineGeometry = new Geometry({
    attributes: {
      aPosition: { buffer: linePosBuf, format: "float32x2" },
      aColor: { buffer: lineColBuf, format: "float32x4" },
    },
    topology: "line-list",
  });
  const nodeGeometry = new Geometry({
    attributes: {
      aPosition: { buffer: nodePosBuf, format: "float32x2" },
      aColor: { buffer: nodeColBuf, format: "float32x4" },
    },
    topology: "point-list",
  });

  const lineMesh = new Mesh<Geometry, Shader>({ geometry: lineGeometry as unknown as MeshGeometry, shader });
  const nodeMesh = new Mesh<Geometry, Shader>({ geometry: nodeGeometry as unknown as MeshGeometry, shader });
  lineMesh.blendMode = "add"; // overlapping lines bloom toward white
  nodeMesh.blendMode = "add";
  app.stage.addChild(lineMesh, nodeMesh);

  return {
    linePos,
    lineCol,
    nodePos,
    draw() {
      linePosBuf.update();
      lineColBuf.update();
      nodePosBuf.update();
      app.render();
    },
    resize(rw: number, rh: number, rdpr: number) {
      app.renderer.resize(Math.max(1, rw), Math.max(1, rh), rdpr);
    },
    destroy() {
      destroyApp(app);
    },
  };
}

// --- Congestion-interpolation program (detail view) ---

// Warm ember ramp matching lib/colorScale.ts STOPS, evaluated on the GPU.
const RAMP_GLSL = `
vec3 ramp(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(120.0, 20.0, 30.0) / 255.0;
  vec3 c1 = vec3(225.0, 40.0, 50.0) / 255.0;
  vec3 c2 = vec3(255.0, 90.0, 40.0) / 255.0;
  vec3 c3 = vec3(255.0, 180.0, 80.0) / 255.0;
  if (t < 0.35) return mix(c0, c1, t / 0.35);
  if (t < 0.7) return mix(c1, c2, (t - 0.35) / 0.35);
  return mix(c2, c3, (t - 0.7) / 0.3);
}
`;

const congVertex = `
in vec2 aPositionFloor;
in vec2 aPositionCeil;
in float aCFloor;
in float aCCeil;
in float aIsUnderground;
uniform float uFrac;
uniform float uScale;
uniform vec2 uCenter;
uniform float uViewScale;
uniform vec2 uViewPan;
out float vC;
out float vIsUnderground;
void main(void) {
  vC = mix(aCFloor, aCCeil, uFrac);
  vIsUnderground = aIsUnderground;
  vec2 aPosition = mix(aPositionFloor, aPositionCeil, uFrac);
  vec2 p = uCenter + (aPosition - uCenter) * uScale;
  p = p * uViewScale + uViewPan;
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const congFragment = `
in float vC;
in float vIsUnderground;
out vec4 finalColor;
${RAMP_GLSL}
void main(void) {
  float c = clamp(vC, 0.0, 1.0);
  float a = mix(0.45, 1.0, c);
  vec3 col = ramp(c);
  if (vIsUnderground > 0.5) {
    col = mix(vec3(0.08, 0.32, 0.95), vec3(0.20, 0.72, 1.0), c);
    a = mix(0.82, 1.0, c);
  }
  finalColor = vec4(col * a, a);
}
`;

const nodeVertex = `
in vec2 aPosition;
uniform float uViewScale;
uniform vec2 uViewPan;
uniform float uPointSize;
uniform float uNodeAlpha;
out float vAlpha;
void main(void) {
  vec2 p = aPosition * uViewScale + uViewPan;
  gl_PointSize = uPointSize;
  gl_Position = vec4(p, 0.0, 1.0);
  vAlpha = uNodeAlpha;
}
`;

const nodeFragment = `
in float vAlpha;
out vec4 finalColor;
void main(void) {
  vec2 c = gl_PointCoord - vec2(0.5);
  float d = dot(c, c);
  if (d > 0.25) discard;
  float edge = smoothstep(0.25, 0.12, d);
  finalColor = vec4(1.0, 0.82, 0.55, edge * vAlpha);
}
`;

const streetVertex = `
in vec2 aPositionFloor;
in vec2 aPositionCeil;
uniform float uFrac;
uniform float uScale;
uniform vec2 uCenter;
uniform float uViewScale;
uniform vec2 uViewPan;
out float vAlpha;
void main(void) {
  vec2 aPosition = mix(aPositionFloor, aPositionCeil, uFrac);
  vec2 p = uCenter + (aPosition - uCenter) * uScale;
  p = p * uViewScale + uViewPan;
  gl_Position = vec4(p, 0.0, 1.0);
  vAlpha = 0.18;
}
`;

const streetFragment = `
in float vAlpha;
out vec4 finalColor;
void main(void) {
  vec3 col = vec3(0.56, 0.62, 0.70);
  finalColor = vec4(col * vAlpha, vAlpha);
}
`;

export interface CongestionRenderer {
  /** OSMnx street-reference vertices for the two bracketing states. */
  streetLinePosFloor: Float32Array;
  streetLinePosCeil: Float32Array;
  /** Bus-route vertices for the two bracketing states. */
  linePosFloor: Float32Array;
  linePosCeil: Float32Array;
  /** Clip-space node positions: nNodes * 2. */
  nodePos: Float32Array;
  /** Per line-vertex congestion for the "from" step. */
  cFloor: Float32Array;
  /** Per line-vertex congestion for the "to" step. */
  cCeil: Float32Array;
  /** One for Underground line vertices, zero for other transport modes. */
  isUnderground: Float32Array;
  /** Upload both bracketing bus-route position buffers. */
  uploadPositions(): void;
  /** Upload both bracketing street-reference position buffers. */
  uploadStreetPositions(): void;
  /** Upload node clip positions after each animation frame. */
  uploadNodes(): void;
  /** Upload congestion buffers after a step boundary changes. */
  uploadColors(): void;
  /** Upload the static Underground mode mask. */
  uploadModes(): void;
  /** Set the 0..1 interpolation between the two bracketing steps. */
  setFrac(frac: number): void;
  /** Set the whole-network breathing scale (1 = base size). */
  setScale(scale: number): void;
  /** Set the clip-space pivot the scale grows around (network center). */
  setCenter(x: number, y: number): void;
  /** Pan/zoom in clip space: p' = p * viewScale + viewPan. */
  setView(scale: number, panX: number, panY: number): void;
  /** Bus-stop point size in screen pixels and opacity (0 hides stops). */
  setNodes(pointSize: number, alpha: number): void;
  /** Render one frame. */
  render(): void;
  resize(w: number, h: number, dpr: number): void;
  destroy(): void;
}

export async function createCongestionRenderer(
  canvas: HTMLCanvasElement,
  nLineVerts: number,
  nNodes: number,
  w: number,
  h: number,
  dpr: number,
  nStreetLineVerts = 0,
): Promise<CongestionRenderer> {
  const app = new Application();
  await app.init({
    canvas,
    width: Math.max(1, w),
    height: Math.max(1, h),
    resolution: dpr,
    autoDensity: false,
    antialias: true,
    background: 0x000000,
    backgroundAlpha: 1,
    autoStart: false,
    preference: "webgl",
  });

  const glProgram = GlProgram.from({ vertex: glsl(congVertex), fragment: glsl(congFragment) });
  const uniforms = new UniformGroup({
    uFrac: { value: 0, type: "f32" },
    uScale: { value: 1, type: "f32" },
    uCenter: { value: new Float32Array([0, 0]), type: "vec2<f32>" },
    uViewScale: { value: 1, type: "f32" },
    uViewPan: { value: new Float32Array([0, 0]), type: "vec2<f32>" },
  });
  const shader = new Shader({ glProgram, resources: { congestionUniforms: uniforms } });

  const n = Math.max(1, nLineVerts);
  const streetN = Math.max(1, nStreetLineVerts);
  const streetLinePosFloor = new Float32Array(streetN * 2);
  const streetLinePosCeil = new Float32Array(streetN * 2);
  const linePosFloor = new Float32Array(n * 2);
  const linePosCeil = new Float32Array(n * 2);
  const cFloor = new Float32Array(n);
  const cCeil = new Float32Array(n);
  const isUnderground = new Float32Array(n);
  const nodePos = new Float32Array(Math.max(1, nNodes) * 2);

  const usage = BufferUsage.VERTEX | BufferUsage.COPY_DST;
  const streetLinePosFloorBuf = new Buffer({ data: streetLinePosFloor, usage, shrinkToFit: false });
  const streetLinePosCeilBuf = new Buffer({ data: streetLinePosCeil, usage, shrinkToFit: false });
  const linePosFloorBuf = new Buffer({ data: linePosFloor, usage, shrinkToFit: false });
  const linePosCeilBuf = new Buffer({ data: linePosCeil, usage, shrinkToFit: false });
  const cFloorBuf = new Buffer({ data: cFloor, usage, shrinkToFit: false });
  const cCeilBuf = new Buffer({ data: cCeil, usage, shrinkToFit: false });
  const isUndergroundBuf = new Buffer({ data: isUnderground, usage, shrinkToFit: false });
  const nodePosBuf = new Buffer({ data: nodePos, usage, shrinkToFit: false });

  const geometry = new Geometry({
    attributes: {
      aPositionFloor: { buffer: linePosFloorBuf, format: "float32x2" },
      aPositionCeil: { buffer: linePosCeilBuf, format: "float32x2" },
      aCFloor: { buffer: cFloorBuf, format: "float32" },
      aCCeil: { buffer: cCeilBuf, format: "float32" },
      aIsUnderground: { buffer: isUndergroundBuf, format: "float32" },
    },
    topology: "line-list",
  });

  const streetUniforms = new UniformGroup({
    uFrac: { value: 0, type: "f32" },
    uScale: { value: 1, type: "f32" },
    uCenter: { value: new Float32Array([0, 0]), type: "vec2<f32>" },
    uViewScale: { value: 1, type: "f32" },
    uViewPan: { value: new Float32Array([0, 0]), type: "vec2<f32>" },
  });
  const streetShader = new Shader({
    glProgram: GlProgram.from({ vertex: glsl(streetVertex), fragment: glsl(streetFragment) }),
    resources: { streetUniforms },
  });
  const streetGeometry = new Geometry({
    attributes: {
      aPositionFloor: { buffer: streetLinePosFloorBuf, format: "float32x2" },
      aPositionCeil: { buffer: streetLinePosCeilBuf, format: "float32x2" },
    },
    topology: "line-list",
  });
  const streetMesh = new Mesh<Geometry, Shader>({
    geometry: streetGeometry as unknown as MeshGeometry,
    shader: streetShader,
  });
  streetMesh.blendMode = "normal";

  const mesh = new Mesh<Geometry, Shader>({ geometry: geometry as unknown as MeshGeometry, shader });
  mesh.blendMode = "add";

  const nodeGlProgram = GlProgram.from({ vertex: glsl(nodeVertex), fragment: glsl(nodeFragment) });
  const nodeUniforms = new UniformGroup({
    uViewScale: { value: 1, type: "f32" },
    uViewPan: { value: new Float32Array([0, 0]), type: "vec2<f32>" },
    uPointSize: { value: 4, type: "f32" },
    uNodeAlpha: { value: 0, type: "f32" },
  });
  const nodeShader = new Shader({
    glProgram: nodeGlProgram,
    resources: { nodeUniforms },
  });
  const nodeGeometry = new Geometry({
    attributes: {
      aPosition: { buffer: nodePosBuf, format: "float32x2" },
    },
    topology: "point-list",
  });
  const nodeMesh = new Mesh<Geometry, Shader>({
    geometry: nodeGeometry as unknown as MeshGeometry,
    shader: nodeShader,
  });
  nodeMesh.blendMode = "add";
  nodeMesh.visible = false;

  app.stage.addChild(streetMesh, mesh, nodeMesh);

  return {
    streetLinePosFloor,
    streetLinePosCeil,
    linePosFloor,
    linePosCeil,
    nodePos,
    cFloor,
    cCeil,
    isUnderground,
    uploadPositions() {
      linePosFloorBuf.update();
      linePosCeilBuf.update();
    },
    uploadStreetPositions() {
      streetLinePosFloorBuf.update();
      streetLinePosCeilBuf.update();
    },
    uploadNodes() {
      nodePosBuf.update();
    },
    uploadColors() {
      cFloorBuf.update();
      cCeilBuf.update();
    },
    uploadModes() {
      isUndergroundBuf.update();
    },
    setFrac(frac: number) {
      uniforms.uniforms.uFrac = frac;
      streetUniforms.uniforms.uFrac = frac;
    },
    setScale(scale: number) {
      uniforms.uniforms.uScale = scale;
      streetUniforms.uniforms.uScale = scale;
    },
    setCenter(x: number, y: number) {
      const c = uniforms.uniforms.uCenter as Float32Array;
      c[0] = x;
      c[1] = y;
      const streetCenter = streetUniforms.uniforms.uCenter as Float32Array;
      streetCenter[0] = x;
      streetCenter[1] = y;
    },
    setView(scale: number, panX: number, panY: number) {
      uniforms.uniforms.uViewScale = scale;
      const pan = uniforms.uniforms.uViewPan as Float32Array;
      pan[0] = panX;
      pan[1] = panY;
      streetUniforms.uniforms.uViewScale = scale;
      const streetPan = streetUniforms.uniforms.uViewPan as Float32Array;
      streetPan[0] = panX;
      streetPan[1] = panY;
      nodeUniforms.uniforms.uViewScale = scale;
      const nodePan = nodeUniforms.uniforms.uViewPan as Float32Array;
      nodePan[0] = panX;
      nodePan[1] = panY;
    },
    setNodes(pointSize: number, alpha: number) {
      nodeUniforms.uniforms.uPointSize = pointSize;
      nodeUniforms.uniforms.uNodeAlpha = alpha;
    },
    render() {
      app.render();
    },
    resize(rw: number, rh: number, rdpr: number) {
      app.renderer.resize(Math.max(1, rw), Math.max(1, rh), rdpr);
    },
    destroy() {
      destroyApp(app);
    },
  };
}
