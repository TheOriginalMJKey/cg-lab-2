#version 450
layout(location = 0) in vec3 position;
layout(location = 0) out vec3 markerColor;

layout(set = 0, binding = 0, std140) uniform Scene {
    mat4 viewProjection;
} scene;

layout(push_constant) uniform Marker {
    mat4 transform;
    vec4 color;
} marker;

const int segments = 24;
const float fullTurn = 6.28318530718;

vec3 ring(int index) {
    float angle = fullTurn * float(index) / float(segments);
    return vec3(cos(angle), sin(angle), 1.0);
}

void main() {
    vec3 p = position;
    if (marker.color.w > 0.5) {
        int line = gl_VertexIndex / 2;
        bool end = gl_VertexIndex % 2 == 1;
        if (line < segments) {
            p = ring(line + int(end));
        } else if (line < segments + 4) {
            p = end ? ring((line - segments) * (segments / 4)) : vec3(0);
        } else {
            p = end ? vec3(0, 0, 1) : vec3(0);
        }
    }
    markerColor = marker.color.rgb;
    gl_Position = scene.viewProjection * marker.transform * vec4(p, 1.0);
}
