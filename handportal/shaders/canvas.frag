#version 330
// Fits the picture on a 16:9 canvas for the virtual camera. A 4:3 webcam gets a
// dim blurred copy of itself at the sides instead of black bars.
uniform sampler2D image;
uniform float image_aspect;
uniform float canvas_aspect;
uniform bool flip;
in vec2 uv;
out vec4 color;
void main() {
    vec2 p = uv - 0.5;
    if (flip) p.x = -p.x;
    float k = image_aspect / canvas_aspect;
    vec2 fit = p * (k < 1.0 ? vec2(1.0 / k, 1.0) : vec2(1.0, k)) + 0.5;
    if (all(greaterThanEqual(fit, vec2(0.0))) && all(lessThanEqual(fit, vec2(1.0)))) {
        color = vec4(texture(image, fit).rgb, 1.0);
        return;
    }
    vec2 fill = p * (k < 1.0 ? vec2(1.0, k) : vec2(1.0 / k, 1.0)) + 0.5;
    vec3 c = vec3(0.0);
    for (int x = -3; x <= 3; x++)
        for (int y = -3; y <= 3; y++)
            c += texture(image, fill + vec2(x, y) * 0.011).rgb;
    color = vec4(c / 49.0 * 0.45, 1.0);
}
