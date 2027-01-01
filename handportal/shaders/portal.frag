#version 330
#define TAU 6.2831853

uniform sampler2D frame;
uniform sampler2DArray history;
uniform int history_head;
uniform int history_len;
uniform float aspect;
uniform vec2 points[10];
uniform int count;
uniform vec2 center;
uniform float radius;
uniform float opened;
uniform int fill;
uniform float detail;
uniform float intensity;
uniform float edge_glow;
uniform float time;

in vec2 uv;
out vec4 color;

vec3 cam(vec2 p) { return texture(frame, p / vec2(aspect, 1.0)).rgb; }
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * noise(p);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p;
        a *= 0.5;
    }
    return v;
}

// signed distance to the outline, negative inside (even-odd, so crossed hands work)
float outline(vec2 p) {
    float d = 1e9, s = 1.0;
    for (int i = 0, j = count - 1; i < count; j = i++) {
        vec2 e = points[j] - points[i];
        vec2 w = p - points[i];
        vec2 b = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-9), 0.0, 1.0);
        d = min(d, dot(b, b));
        bvec3 c = bvec3(p.y >= points[i].y, p.y < points[j].y, e.x * w.y > e.y * w.x);
        if (all(c) || all(not(c))) s = -s;
    }
    return s * sqrt(d);
}

vec3 color_bands(vec2 p) {
    vec3 c = cam(p);
    vec3 v = mix(c, vec3(luma(c)), 0.35);
    float bands = mix(1.0, 7.0, detail);
    vec3 o = 0.5 + 0.5 * cos(TAU * (v * bands + vec3(0.0, 0.33, 0.67) + time * 0.25));
    return clamp(mix(vec3(luma(o)), o, 1.35), 0.0, 1.0);
}

vec3 thermal(vec2 p) {
    float r = mix(0.012, 0.002, detail), l = 0.0;
    for (int i = 0; i < 8; i++) {
        float a = TAU * float(i) / 8.0;
        l += luma(cam(p + r * vec2(cos(a), sin(a))));
    }
    l = clamp(l / 8.0 * 1.15 + 0.03 * sin(time * 2.0 + p.y * 9.0), 0.0, 1.0);
    vec3 a = vec3(0.02, 0.0, 0.18), b = vec3(0.45, 0.0, 0.62), c = vec3(0.95, 0.22, 0.2);
    vec3 d = vec3(1.0, 0.72, 0.05), e = vec3(1.0, 1.0, 0.88);
    l *= 4.0;
    return l < 1.0 ? mix(a, b, l) : l < 2.0 ? mix(b, c, l - 1.0)
         : l < 3.0 ? mix(c, d, l - 2.0) : mix(d, e, l - 3.0);
}

vec3 neon(vec2 p) {
    float o = mix(0.0035, 0.0012, detail);
    float tl = luma(cam(p + vec2(-o, -o))), tr = luma(cam(p + vec2(o, -o)));
    float bl = luma(cam(p + vec2(-o, o))), br = luma(cam(p + vec2(o, o)));
    vec2 g = vec2(tr + br - tl - bl, bl + br - tl - tr);
    float m = smoothstep(0.06, 0.5, length(g));
    vec3 hue = 0.5 + 0.5 * cos(atan(g.y, g.x) + time + p.y * 3.0 + vec3(0.0, 2.1, 4.2));
    return cam(p) * 0.07 + hue * m * 1.9;
}

vec3 kaleidoscope(vec2 p) {
    vec2 q = p - center;
    float wedge = TAU / (2.0 * floor(mix(3.0, 9.0, detail)));
    float a = atan(q.y, q.x) + time * 0.3;
    a = abs(mod(a, 2.0 * wedge) - wedge);
    return cam(center + length(q) * vec2(cos(a - 1.2), sin(a - 1.2)) * 1.2);
}

vec3 halftone(vec2 p) {
    float cells = mix(40.0, 130.0, detail);
    mat2 r = mat2(0.866, 0.5, -0.5, 0.866);
    vec2 g = r * p * cells;
    vec2 mid = (floor(g) + 0.5) * r / cells;
    vec3 c = cam(mid);
    float dotr = sqrt(luma(c)) * 0.72;
    float m = smoothstep(dotr + 0.09, dotr - 0.09, length(fract(g) - 0.5));
    return mix(vec3(0.05, 0.04, 0.09), c / max(max(c.r, max(c.g, c.b)), 0.15), m);
}

vec3 glass(vec2 p) {
    float f = mix(8.0, 40.0, detail);
    vec2 o = vec2(noise(p * f + time), noise(p * f + 40.0 - time)) - 0.5;
    float k = 0.07;
    return vec3(cam(p + o * k).r, cam(p + o * k * 1.25).g, cam(p + o * k * 1.5).b) * 1.05
         + 0.25 * pow(max(0.0, o.x + o.y), 2.0);
}

vec3 past(vec2 p, float age) {
    age = clamp(age, 0.0, 1.0) * float(max(history_len - 1, 0));
    int a = int(age), b = min(a + 1, max(history_len - 1, 0));
    int n = textureSize(history, 0).z;
    vec2 t = p / vec2(aspect, 1.0);
    return mix(texture(history, vec3(t, (history_head - a + n) % n)).rgb,
               texture(history, vec3(t, (history_head - b + n) % n)).rgb, fract(age));
}

vec3 rewind(vec2 p) {
    vec3 c = past(p, mix(0.25, 1.0, detail));
    float scan = 0.93 + 0.07 * sin(p.y * 900.0);
    return mix(vec3(luma(c)), c, 0.55) * vec3(1.05, 1.0, 0.86) * scan;
}

vec3 slit_scan(vec2 p) {
    float across = (p.y - center.y) / max(radius, 1e-3) * 0.5 + 0.5;
    return past(p, across * mix(0.4, 1.0, detail));
}

vec3 space(vec2 p) {
    // parallax: nearer layers move more when the portal moves
    vec2 q = p - center;
    float cloud = fbm(q * 3.0 + center * 0.6 + time * 0.03);
    float dust = fbm(q * 7.0 + center + cloud * 2.0);
    vec3 c = mix(vec3(0.01, 0.01, 0.04), vec3(0.32, 0.1, 0.42), smoothstep(0.35, 0.8, cloud));
    c += vec3(0.1, 0.28, 0.42) * smoothstep(0.45, 0.9, dust);
    for (int i = 0; i < 3; i++) {
        float z = mix(18.0, 46.0, detail) * (1.0 + float(i) * 0.7);
        vec2 g = (q + center * (0.5 - 0.15 * float(i))) * z + float(i) * 17.0;
        vec2 id = floor(g);
        float h = hash(id);
        if (h > 0.82) {
            vec2 o = vec2(hash(id + 3.1), hash(id + 7.7)) * 0.6 + 0.2;
            float tw = 0.7 + 0.3 * sin(time * 4.0 + h * 90.0);
            c += smoothstep(0.12, 0.0, length(fract(g) - o)) * tw * mix(vec3(0.7, 0.8, 1.0), vec3(1.0, 0.85, 0.7), hash(id + 1.3));
        }
    }
    return c;
}

vec3 effect(vec2 p) {
    if (fill == 0) return color_bands(p);
    if (fill == 1) return thermal(p);
    if (fill == 2) return neon(p);
    if (fill == 3) return kaleidoscope(p);
    if (fill == 4) return halftone(p);
    if (fill == 5) return glass(p);
    if (fill == 6) return rewind(p);
    if (fill == 7) return slit_scan(p);
    return space(p);
}

void main() {
    vec2 p = uv * vec2(aspect, 1.0);
    float d = outline(p);
    float px = fwidth(p.y);
    float inside = smoothstep(px, -px, d) * opened;
    float rim = (exp(-abs(d) * 420.0) + 0.35 * exp(-abs(d) * 70.0)) * edge_glow * 1.6 * opened;
    if (inside + rim < 0.002) discard;

    vec3 c = vec3(0.0);
    if (inside > 0.0) c = mix(cam(p), effect(p), intensity);
    vec3 hue = 0.6 + 0.4 * cos(time * 0.8 + (p.x + p.y) * 3.0 + vec3(0.0, 2.1, 4.2));
    // premultiplied: the fill covers the video, the rim only adds light
    color = vec4(c * inside + hue * rim, inside);
}
