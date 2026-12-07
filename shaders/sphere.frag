#version 450
layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 0) out vec4 color;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 viewProjection;
    vec4 camera;
    vec4 ambient;
    vec4 sunDirection;
    vec4 sunColorPower;
    uvec4 counts;
} scene;

struct Point { vec4 position; vec4 colorPower; };
struct Spot { vec4 position; vec4 colorPower; vec4 directionInner; vec4 outer; };
layout(set = 0, binding = 1, std430) readonly buffer Points { Point lights[]; } points;
layout(set = 0, binding = 2, std430) readonly buffer Spots { Spot lights[]; } spots;

layout(set = 1, binding = 0, std140) uniform Model {
    mat4 transform;
    mat4 normalTransform;
    vec4 albedo;
    vec4 specularShininess;
} model;

vec3 unitVector(vec3 v) {
    return v * inversesqrt(max(dot(v, v), 1e-8));
}

vec3 blinnPhong(vec3 n, vec3 v, vec3 l, vec3 incident) {
    float diffuse = max(dot(n, l), 0.0);
    float specular = diffuse > 0.0
        ? pow(max(dot(n, unitVector(l + v)), 0.0), model.specularShininess.w)
        : 0.0;
    return incident * (model.albedo.rgb * diffuse + model.specularShininess.rgb * specular);
}

void main() {
    vec3 n = normalize(worldNormal);
    vec3 v = unitVector(scene.camera.xyz - worldPosition);
    vec3 result = model.albedo.rgb * scene.ambient.rgb * scene.ambient.w;
    result += blinnPhong(n, v, -scene.sunDirection.xyz,
                         scene.sunColorPower.rgb * scene.sunColorPower.w);
    for (uint i = 0; i < scene.counts.x; ++i) {
        Point light = points.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        vec3 incident = light.colorPower.rgb * light.colorPower.w / max(dot(delta, delta), 1e-4);
        result += blinnPhong(n, v, unitVector(delta), incident);
    }
    for (uint i = 0; i < scene.counts.y; ++i) {
        Spot light = spots.lights[i];
        vec3 delta = light.position.xyz - worldPosition;
        vec3 l = unitVector(delta);
        float cosine = dot(-l, light.directionInner.xyz);
        float inner = light.directionInner.w;
        float outer = light.outer.x;
        float cone = inner > outer ? smoothstep(outer, inner, cosine) : step(outer, cosine);
        vec3 incident = light.colorPower.rgb * light.colorPower.w * cone / max(dot(delta, delta), 1e-4);
        result += blinnPhong(n, v, l, incident);
    }
    color = vec4(result / (1.0 + result), 1.0);
}
