#version 330
uniform sampler2D scene;
uniform sampler2D halo;
uniform float strength;
in vec2 uv;
out vec4 color;
void main() {
    vec3 c = texture(scene, uv).rgb + texture(halo, uv).rgb * strength;
    // leave the camera image alone and only roll off what would clip
    vec3 over = max(c - 0.9, 0.0);
    color = vec4(min(c, 0.9) + 0.1 * (1.0 - exp(-over * 3.0)), 1.0);
}
