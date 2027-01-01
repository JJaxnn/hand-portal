#version 330
uniform sampler2D frame;
uniform float light;
in vec2 uv;
out vec4 color;
void main() {
    vec3 c = texture(frame, uv).rgb;
    // brighten with a curve so a lit window doesn't blow out
    c = light > 1.0 ? pow(c, vec3(1.0 / light)) : c * light;
    color = vec4(c, 1.0);
}
