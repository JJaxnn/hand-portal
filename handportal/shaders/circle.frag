#version 330
#define TAU 6.2831853
uniform float aspect;
uniform vec2 center;
uniform float radius;
uniform mat2 to_palm;
uniform float opened;
uniform float time;
uniform vec3 hot;
uniform vec3 cold;

in vec2 uv;
out vec4 color;

float hash(float n) { return fract(sin(n * 91.345) * 47453.5453); }

mat2 turn(float a) { return mat2(cos(a), sin(a), -sin(a), cos(a)); }

// distance to a regular polygon outline
float polygon(vec2 p, float sides, float r) {
    float seg = TAU / sides;
    float a = mod(atan(p.y, p.x) + seg * 0.5, seg) - seg * 0.5;
    return abs(length(p) * cos(a) - r * cos(seg * 0.5));
}

void main() {
    vec2 p = to_palm * (uv * vec2(aspect, 1.0) - center) / (radius * (0.35 + 0.65 * opened));
    float d = length(p);
    if (d > 1.25) discard;
    float w = max(fwidth(d), 0.008);

    float line = 1e9;
    line = min(line, abs(d - 1.0));
    line = min(line, abs(d - 0.90));
    line = min(line, abs(d - 0.60));
    line = min(line, abs(d - 0.22));
    line = min(line, max(polygon(turn(time * 0.7) * p, 4.0, 0.88), d - 0.90));
    line = min(line, max(polygon(turn(time * 0.7 + TAU / 8.0) * p, 4.0, 0.88), d - 0.90));
    line = min(line, polygon(turn(-time * 1.1) * p, 3.0, 0.59));
    line = min(line, polygon(turn(-time * 1.1 + TAU / 6.0) * p, 3.0, 0.59));

    // marks between the outer rings
    float a = atan(p.y, p.x) / TAU - time * 0.06;
    float cell = a * 36.0, id = mod(floor(cell), 36.0);
    vec2 g = vec2((fract(cell) - 0.5) * 0.17, d - 0.95);
    float mark = hash(id) > 0.5 ? abs(g.x) : abs(length(g) - 0.018);
    if (hash(id + 40.0) > 0.6) mark = min(mark, abs(g.y));
    if (abs(g.y) < 0.032) line = min(line, mark);

    float core = smoothstep(w * 1.5, 0.0, line);
    float halo = exp(-line * 38.0) * smoothstep(1.25, 1.0, d);
    float flicker = 0.9 + 0.1 * sin(time * 21.0 + d * 9.0);
    color = vec4((hot * core * 1.5 + cold * halo * 0.75) * opened * flicker, 0.0);
}
