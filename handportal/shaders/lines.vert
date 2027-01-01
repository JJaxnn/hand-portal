#version 330
uniform float aspect;
uniform float pixel;
in vec4 in_ends;
in float in_width;
in vec4 in_color;
out vec2 pos;
flat out vec4 ends;
flat out float width;
flat out vec4 tint;
void main() {
    vec2 a = in_ends.xy, b = in_ends.zw;
    vec2 d = b - a;
    float len = length(d);
    d = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    float pad = in_width + pixel * 1.5;
    vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    pos = mix(a - d * pad, b + d * pad, corner.x) + vec2(-d.y, d.x) * pad * (corner.y * 2.0 - 1.0);
    ends = in_ends;
    width = in_width;
    tint = in_color;
    gl_Position = vec4(pos / vec2(aspect, 1.0) * 2.0 - 1.0, 0.0, 1.0);
}
