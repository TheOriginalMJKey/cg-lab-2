#version 450
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 viewProjection;
    vec4 camera;
    vec4 ambient;
    vec4 sunDirection;
    vec4 sunColorPower;
    uvec4 counts;
} scene;

layout(set = 1, binding = 0, std140) uniform Model {
    mat4 transform;
    mat4 normalTransform;
    vec4 albedo;
    vec4 specularShininess;
} model;

layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;

void main() {
    vec4 world = model.transform * vec4(position, 1.0);
    worldPosition = world.xyz;
    worldNormal = mat3(model.normalTransform) * normal;
    gl_Position = scene.viewProjection * world;
}
