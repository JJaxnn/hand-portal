#version 330
// Glow around the black hole, and the flash when it gets let go.
uniform float aspect;
uniform vec2 center;
uniform float radius;
uniform float roll;
uniform float glow;
uniform float burst;
uniform float wave;
uniform vec3 hot;
uniform vec3 cold;

in vec2 uv;
out vec4 color;

void main() {
    vec2 q = uv * vec2(aspect, 1.0) - center;
    float d = length(q);
    float shadow = smoothstep(2.5 * radius, 3.4 * radius, d);

    float size = radius * (4.5 + 5.0 * burst);
    vec3 c = mix(cold, hot, exp(-d / size)) * exp(-d * d / (size * size * 1.6)) * (glow + burst * 0.75);

    vec2 s = vec2(cos(roll) * q.x + sin(roll) * q.y, -sin(roll) * q.x + cos(roll) * q.y);
    c += hot * exp(-abs(s.y) * (110.0 - 50.0 * burst)) * exp(-abs(s.x) * 3.2) * (glow * 0.25 + burst * 0.8);

    if (wave >= 0.0) {
        float front = 0.05 + 1.15 * (1.0 - exp(-1.8 * wave));
        float w = (d - front) / (0.012 + 0.03 * wave);
        float trail = smoothstep(front, front * 0.4, d) * step(d, front);
        c += (hot * exp(-w * w) * 1.1 + cold * (1.0 - trail) * step(d, front) * 0.18) * exp(-3.0 * wave);
    }
    color = vec4(c * shadow, 0.0);
}
