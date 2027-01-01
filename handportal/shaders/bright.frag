#version 330
uniform sampler2D source;
in vec2 uv;
out vec4 color;
void main() {
    // the scene is HDR, so anything clearly above white is a light source
    vec3 c = texture(source, uv).rgb;
    float m = max(c.r, max(c.g, c.b));
    color = vec4(c * smoothstep(0.95, 1.6, m), 1.0);
}
