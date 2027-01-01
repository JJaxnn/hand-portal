#version 330
uniform sampler2D source;
uniform vec2 direction;
in vec2 uv;
out vec4 color;
void main() {
    vec2 o = direction / vec2(textureSize(source, 0));
    vec3 c = texture(source, uv).rgb * 0.227027;
    c += (texture(source, uv + o * 1.384615).rgb + texture(source, uv - o * 1.384615).rgb) * 0.316216;
    c += (texture(source, uv + o * 3.230769).rgb + texture(source, uv - o * 3.230769).rgb) * 0.070270;
    color = vec4(c, 1.0);
}
