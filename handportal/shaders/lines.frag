#version 330
uniform float pixel;
uniform bool glow;
in vec2 pos;
flat in vec4 ends;
flat in float width;
flat in vec4 tint;
out vec4 color;
void main() {
    vec2 e = ends.zw - ends.xy, w = pos - ends.xy;
    float d = length(w - e * clamp(dot(w, e) / max(dot(e, e), 1e-9), 0.0, 1.0));
    float a = glow ? pow(max(1.0 - d / (width + pixel), 0.0), 1.5)
                   : smoothstep(width + pixel * 0.7, width - pixel * 0.7, d);
    a *= tint.a;
    color = vec4(tint.rgb * a * (glow ? 1.8 : 1.0), glow ? 0.0 : a);
}
