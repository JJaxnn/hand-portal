#version 330
// Light paths around a Schwarzschild black hole. Lengths are in units of its
// radius, and for photons the bending reduces to a = -1.5 h^2 r / |r|^5.

uniform sampler2D scene;
uniform float aspect;
uniform vec2 center;
uniform float radius;
uniform float reach;
uniform float roll;
uniform float tilt;
uniform float phase;
uniform float brightness;
uniform int steps;
uniform vec3 hot;
uniform vec3 cold;

in vec2 uv;
out vec4 color;

const float DISK_IN = 2.6;
const float DISK_OUT = 7.6;

float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// wraps in x after `period` cells so the disk has no seam
float ring_noise(vec2 p, float period) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float x0 = mod(i.x, period), x1 = mod(i.x + 1.0, period);
    return mix(mix(hash(vec2(x0, i.y)), hash(vec2(x1, i.y)), f.x),
               mix(hash(vec2(x0, i.y + 1.0)), hash(vec2(x1, i.y + 1.0)), f.x), f.y);
}

float gas(float r, float angle, float t) {
    float turn = (angle - t * 5.0 * pow(r, -1.5)) / 6.2831853;
    return 0.6 * ring_noise(vec2(turn * 14.0, r * 2.6), 14.0)
         + 0.4 * ring_noise(vec2(turn * 37.0, r * 7.0 + 9.0), 37.0);
}

vec4 disk(vec3 p, vec3 dir) {
    float r = length(p.xz);
    if (r < DISK_IN || r > DISK_OUT) return vec4(0.0);
    float angle = atan(p.z, p.x);

    // inner rings lap the outer ones and would wind up forever, so crossfade
    // between two copies that restart half a cycle apart
    const float CYCLE = 16.0;
    float a = fract(phase / CYCLE), b = fract(phase / CYCLE + 0.5);
    float n = mix(gas(r, angle, a * CYCLE), gas(r, angle + 2.0, b * CYCLE), abs(2.0 * a - 1.0));

    float x = (r - DISK_IN) / (DISK_OUT - DISK_IN);
    float density = smoothstep(0.0, 0.06, x) * pow(1.0 - x, 1.4) * smoothstep(0.18, 0.75, n);

    // the side turning towards us is brighter
    vec3 orbit = vec3(-p.z, 0.0, p.x) / r;
    float beta = 0.48 / sqrt(r - 1.0);
    float doppler = pow(sqrt(1.0 - beta * beta) / (1.0 + beta * dot(orbit, dir)), 2.4);

    vec3 c = mix(hot, cold, smoothstep(0.0, 0.75, x)) + 0.35 * pow(1.0 - x, 6.0);
    return vec4(c * density * doppler * brightness * 1.5, clamp(density * 1.3, 0.0, 0.95));
}

void main() {
    vec2 p = uv * vec2(aspect, 1.0);
    vec2 q = (p - center) / radius;
    float cr = cos(roll), sr = sin(roll);
    q = vec2(cr * q.x + sr * q.y, -sr * q.x + cr * q.y);
    float b2 = dot(q, q);
    if (b2 >= reach * reach) discard;

    float ct = cos(tilt), st = sin(tilt);
    mat3 to_disk = mat3(1.0, 0.0, 0.0, 0.0, ct, st, 0.0, -st, ct);
    vec3 pos = to_disk * vec3(q, -sqrt(reach * reach - b2));
    vec3 dir = to_disk * vec3(0.0, 0.0, 1.0);
    vec3 h = cross(pos, dir);
    float h2 = dot(h, h);

    vec3 light = vec3(0.0);
    float through = 1.0;
    bool captured = false;
    int crossings = 0;
    for (int i = 0; i < steps; i++) {
        float r2 = dot(pos, pos), r = sqrt(r2);
        if (r < 1.0) { captured = true; break; }
        if (r > reach + 0.01 && dot(pos, dir) > 0.0) break;
        float dt = clamp((r - 0.8) * 9.0 / float(steps), 0.04, 2.2);
        dir += -1.5 * h2 * pos / (r2 * r2 * r) * dt;
        vec3 next = pos + dir * dt;
        // the third image of the disk is thinner than a pixel and only shimmers
        if (next.y * pos.y < 0.0 && crossings++ < 2) {
            vec4 d = disk(mix(pos, next, pos.y / (pos.y - next.y)), normalize(dir));
            light += through * d.rgb;
            through *= 1.0 - d.a;
            if (through < 0.03) break;
        }
        pos = next;
    }
    // rays that are still circling when we run out of steps never really left
    if (dot(pos, pos) < 9.0) captured = true;

    vec3 behind = vec3(0.0);
    if (!captured) {
        vec3 o = transpose(to_disk) * pos;
        vec3 v = transpose(to_disk) * normalize(dir);
        vec2 hit = o.xy + v.xy * max(reach - o.z, 0.0) / max(v.z, 0.12);
        vec2 shift = (hit - q) * (1.0 - smoothstep(0.55, 1.0, sqrt(b2) / reach));
        hit = q + shift;
        hit = vec2(cr * hit.x - sr * hit.y, sr * hit.x + cr * hit.y);
        behind = texture(scene, (center + hit * radius) / vec2(aspect, 1.0)).rgb;
        // gravity well: darken towards the shadow
        behind *= mix(0.55, 1.0, smoothstep(2.6, 7.0, sqrt(b2)));
        // rays thrown back at the camera would sample garbage
        behind *= smoothstep(-0.1, 0.35, v.z);
    }
    color = vec4(behind * through + light, 1.0);
}
