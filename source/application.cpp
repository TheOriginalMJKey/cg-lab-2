#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <imgui.h>

namespace application {
namespace {

using graphics::internal::context;

constexpr uint16_t segments = 12;
constexpr uint16_t rings = 8;
constexpr uint16_t vertexCount = segments * rings + 2;
constexpr float panelWidth = 345.0f;

struct Buffer {
    VkBuffer handle{};
    VmaAllocation allocation{};
};

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
};

struct SceneUniform {
    glm::mat4 viewProjection;
    glm::vec4 camera;
    glm::vec4 ambient;
    glm::vec4 sunDirection;
    glm::vec4 sunColorPower;
    glm::uvec4 counts;
};

struct MaterialUniform {
    glm::mat4 transform;
    glm::mat4 normalTransform;
    glm::vec4 albedo;
    glm::vec4 specularShininess;
};

struct PointGpu {
    glm::vec4 position;
    glm::vec4 colorPower;
};

struct SpotGpu {
    glm::vec4 position;
    glm::vec4 colorPower;
    glm::vec4 directionInner;
    glm::vec4 outer;
};

struct Marker {
    glm::mat4 transform;
    glm::vec4 color;
};

static_assert(sizeof(SceneUniform) == 144 && offsetof(SceneUniform, counts) == 128);
static_assert(sizeof(MaterialUniform) == 160 && offsetof(MaterialUniform, albedo) == 128);
static_assert(sizeof(PointGpu) == 32 && sizeof(SpotGpu) == 64 && sizeof(Marker) == 80);

struct Object {
    glm::vec3 position;
    glm::vec3 rotation{0};
    glm::vec3 scale{1};
    glm::vec3 albedo;
    glm::vec3 specular{0.8f};
    float shininess = 36;
    Buffer uniform;
    VkDescriptorSet set{};
};

struct PointLight {
    glm::vec3 position{-2.45f, 1.15f, 1.5f};
    glm::vec3 color{0.24f, 0.6f, 1.f};
    float power = 9;
};

struct SpotLight {
    glm::vec3 position{2.35f, 1.55f, 1.8f};
    glm::vec3 color{1.0f, 0.37f, 0.14f};
    float power = 18;
    glm::vec2 angles{-27, -32};
    float inner = 14;
    float outer = 35;
};

struct LightBuffer {
    Buffer buffer;
    size_t capacity{};
};

std::array<Object, 2> objects{{
    {.position = {-1.3f, 0, 0}, .albedo = {0.25f, 0.63f, 0.83f}},
    {.position = {1.28f, -0.07f, 0}, .scale = {0.97f, 0.90f, 0.97f},
     .albedo = {0.84f, 0.45f, 0.26f}, .shininess = 52},
}};
std::vector<PointLight> points{PointLight{}};
std::vector<SpotLight> spots{SpotLight{}};
glm::vec3 cameraPosition{0, 0.95f, 7.3f};
glm::vec2 cameraAngles{0, -7.5f};
float fov = 43;
glm::vec3 ambientColor{0.61f, 0.72f, 1};
float ambientPower = 0.13f;
glm::vec2 sunAngles{-26, -40};
glm::vec3 sunColor{0.8f, 0.88f, 1};
float sunPower = 0.72f;
bool showMarkers = true;
int selected{};
uint32_t maxStorageRange{};
Buffer vertices, indices, sceneUniform;
LightBuffer pointBuffer, spotBuffer;
uint32_t indexCount{};
VkDescriptorSetLayout sceneLayout{}, modelLayout{};
VkDescriptorPool descriptorPool{};
VkDescriptorSet sceneSet{};
VkPipelineLayout pipelineLayout{};
VkPipeline pipeline{}, markerPipeline{}, conePipeline{};
std::array<VkShaderModule, 4> shaders{};

glm::vec3 direction(glm::vec2 angles) {
    const auto r = glm::radians(angles);
    return {std::sin(r.x) * std::cos(r.y), std::sin(r.y), -std::cos(r.x) * std::cos(r.y)};
}

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + std::to_string(result));
    }
}

void writeBuffer(const Buffer& buffer, const void* data, VkDeviceSize size) {
    check(vmaCopyMemoryToAllocation(context.allocator, data, buffer.allocation, 0, size),
          "vmaCopyMemoryToAllocation");
}

void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage) {
    const VkBufferCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VmaAllocationCreateInfo allocation{
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };
    check(vmaCreateBuffer(context.allocator, &info, &allocation, &buffer.handle,
                          &buffer.allocation, nullptr), "vmaCreateBuffer");
}

void createMesh() {
    std::array<glm::vec3, vertexCount> positions;
    positions.front() = {0, 1, 0};
    positions.back() = {0, -1, 0};

    for (uint16_t ring = 0; ring < rings; ++ring) {
        const float theta = glm::pi<float>() * (ring + 1) / (rings + 1);
        for (uint16_t segment = 0; segment < segments; ++segment) {
            const float phi = glm::two_pi<float>() * segment / segments;
            positions[1 + ring * segments + segment] = {
                std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi),
            };
        }
    }

    std::vector<uint16_t> elements;
    elements.reserve(6 * rings * segments);
    for (uint16_t segment = 0; segment < segments; ++segment) {
        const uint16_t next = (segment + 1) % segments;
        elements.insert(elements.end(), {0, uint16_t(1 + next), uint16_t(1 + segment)});
        for (uint16_t ring = 0; ring + 1 < rings; ++ring) {
            const uint16_t a = 1 + ring * segments + segment;
            const uint16_t b = 1 + ring * segments + next;
            const uint16_t c = a + segments;
            const uint16_t d = b + segments;
            elements.insert(elements.end(), {a, b, c, b, d, c});
        }
        const uint16_t lastRing = 1 + (rings - 1) * segments;
        elements.insert(elements.end(), {vertexCount - 1, uint16_t(lastRing + segment),
                                         uint16_t(lastRing + next)});
    }

    std::array<Vertex, vertexCount> mesh;
    for (size_t i = 0; i < mesh.size(); ++i) {
        mesh[i] = {positions[i], glm::normalize(positions[i])};
    }
    const VkDeviceSize indexBytes = elements.size() * sizeof(elements[0]);
    createBuffer(vertices, sizeof(mesh), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    writeBuffer(vertices, mesh.data(), sizeof(mesh));
    createBuffer(indices, indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    writeBuffer(indices, elements.data(), indexBytes);
    indexCount = static_cast<uint32_t>(elements.size());
}

void bindBuffer(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                const Buffer& buffer, VkDeviceSize size) {
    const VkDescriptorBufferInfo bufferInfo{buffer.handle, 0, size};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = binding,
        .descriptorCount = 1, .descriptorType = type, .pBufferInfo = &bufferInfo,
    };
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

VkDescriptorSetLayout createLayout(const VkDescriptorSetLayoutBinding* bindings, uint32_t count) {
    const VkDescriptorSetLayoutCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = count, .pBindings = bindings,
    };
    VkDescriptorSetLayout layout{};
    check(vkCreateDescriptorSetLayout(context.device, &info, nullptr, &layout),
          "vkCreateDescriptorSetLayout");
    return layout;
}

void createDescriptors() {
    constexpr auto ubo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr auto ssbo = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    const VkDescriptorSetLayoutBinding uniform{
        0, ubo, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr,
    };
    const VkDescriptorSetLayoutBinding bindings[]{
        uniform,
        {1, ssbo, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, ssbo, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    sceneLayout = createLayout(bindings, 3);
    modelLayout = createLayout(&uniform, 1);
    const VkDescriptorPoolSize sizes[]{{ubo, 3}, {ssbo, 2}};
    const VkDescriptorPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 3, .poolSizeCount = 2, .pPoolSizes = sizes,
    };
    check(vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool),
          "vkCreateDescriptorPool");
    const VkDescriptorSetLayout layouts[]{sceneLayout, modelLayout, modelLayout};
    VkDescriptorSet sets[3];
    const VkDescriptorSetAllocateInfo allocInfo{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptorPool, .descriptorSetCount = 3, .pSetLayouts = layouts,
    };
    check(vkAllocateDescriptorSets(context.device, &allocInfo, sets), "vkAllocateDescriptorSets");
    sceneSet = sets[0];
    createBuffer(sceneUniform, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    bindBuffer(sceneSet, 0, ubo, sceneUniform, sizeof(SceneUniform));
    for (size_t i = 0; i < objects.size(); ++i) {
        auto& object = objects[i];
        object.set = sets[i + 1];
        createBuffer(object.uniform, sizeof(MaterialUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        bindBuffer(object.set, 0, ubo, object.uniform, sizeof(MaterialUniform));
    }
}

template<typename Light>
void uploadLights(LightBuffer& storage, uint32_t binding, const std::vector<Light>& lights) {
    const size_t required = std::max(size_t{1}, lights.size());
    if (required > storage.capacity) {
        const size_t maxCapacity = maxStorageRange / sizeof(Light);
        const size_t capacity = std::min(maxCapacity, std::max(required, 2 * storage.capacity));
        const auto bytes = capacity * sizeof(Light);
        Buffer replacement;
        createBuffer(replacement, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        bindBuffer(sceneSet, binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, replacement, bytes);
        vmaDestroyBuffer(context.allocator, storage.buffer.handle, storage.buffer.allocation);
        storage = {replacement, capacity};
    }
    if (!lights.empty()) {
        writeBuffer(storage.buffer, lights.data(), lights.size() * sizeof(Light));
    }
}

VkShaderModule loadShader(const char* filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size % sizeof(uint32_t) != 0) {
        throw std::runtime_error(std::string("Invalid SPIR-V file: ") + filename);
    }
    std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
    if (!file.seekg(0).read(reinterpret_cast<char*>(code.data()), size)) {
        throw std::runtime_error(std::string("Cannot read SPIR-V file: ") + filename);
    }
    const VkShaderModuleCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = static_cast<size_t>(size), .pCode = code.data(),
    };
    VkShaderModule shader{};
    check(vkCreateShaderModule(context.device, &info, nullptr, &shader), "vkCreateShaderModule");
    return shader;
}

void createPipeline(VkPipeline& handle, VkShaderModule vertexShader, VkShaderModule fragmentShader,
                    VkPrimitiveTopology topology, bool lighting) {
    const VkPipelineShaderStageCreateInfo stages[] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_VERTEX_BIT, vertexShader, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
         VK_SHADER_STAGE_FRAGMENT_BIT, fragmentShader, "main", nullptr},
    };
    const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
    };
    const VkPipelineVertexInputStateCreateInfo vertexInput{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = lighting ? 2u : 1u, .pVertexAttributeDescriptions = attributes,
    };
    const VkPipelineInputAssemblyStateCreateInfo assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = topology,
    };
    const VkPipelineViewportStateCreateInfo viewportState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .scissorCount = 1,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo depth{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState colorAttachment{
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &colorAttachment,
    };
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2, .pDynamicStates = states,
    };
    const VkGraphicsPipelineCreateInfo info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages, .pVertexInputState = &vertexInput,
        .pInputAssemblyState = &assembly, .pViewportState = &viewportState,
        .pRasterizationState = &rasterization, .pMultisampleState = &multisample,
        .pDepthStencilState = &depth, .pColorBlendState = &blend, .pDynamicState = &dynamic,
        .layout = pipelineLayout, .renderPass = context.render_pass,
    };
    check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &handle),
          "vkCreateGraphicsPipelines");
}

void createPipelines() {
    const VkDescriptorSetLayout layouts[]{sceneLayout, modelLayout};
    const VkPushConstantRange markerRange{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Marker)};
    const VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2, .pSetLayouts = layouts,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &markerRange,
    };
    check(vkCreatePipelineLayout(context.device, &layoutInfo, nullptr, &pipelineLayout),
          "vkCreatePipelineLayout");
    shaders[0] = loadShader(LAB_SHADER_DIR "/sphere.vert.spv");
    shaders[1] = loadShader(LAB_SHADER_DIR "/sphere.frag.spv");
    shaders[2] = loadShader(LAB_SHADER_DIR "/marker.vert.spv");
    shaders[3] = loadShader(LAB_SHADER_DIR "/marker.frag.spv");
    createPipeline(pipeline, shaders[0], shaders[1], VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
    createPipeline(markerPipeline, shaders[2], shaders[3], VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
    createPipeline(conePipeline, shaders[2], shaders[3], VK_PRIMITIVE_TOPOLOGY_LINE_LIST, false);
    for (auto& shader : shaders) {
        vkDestroyShaderModule(context.device, shader, nullptr);
        shader = VK_NULL_HANDLE;
    }
}

glm::mat4 modelMatrix(const Object& object) {
    const glm::vec3 position = object.position;
    const glm::vec3 rotation = glm::radians(object.rotation);
    glm::mat4 model = glm::translate(glm::mat4(1), position);
    model = glm::rotate(model, rotation.z, {0, 0, 1});
    model = glm::rotate(model, rotation.y, {0, 1, 0});
    model = glm::rotate(model, rotation.x, {1, 0, 0});
    return glm::scale(model, object.scale);
}

} // namespace

bool initialize() {
    try {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(context.physical_device, &properties);
        maxStorageRange = properties.limits.maxStorageBufferRange;
        createMesh();
        createDescriptors();
        createPipelines();
        return true;
    } catch (const std::exception& error) {
        std::cerr << "Lab initialization failed: " << error.what() << '\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    vkDeviceWaitIdle(context.device);
    vkDestroyPipeline(context.device, conePipeline, nullptr);
    vkDestroyPipeline(context.device, markerPipeline, nullptr);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    for (const auto shader : shaders) {
        vkDestroyShaderModule(context.device, shader, nullptr);
    }
    vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, modelLayout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, sceneLayout, nullptr);
    vmaDestroyBuffer(context.allocator, sceneUniform.handle, sceneUniform.allocation);
    vmaDestroyBuffer(context.allocator, pointBuffer.buffer.handle, pointBuffer.buffer.allocation);
    vmaDestroyBuffer(context.allocator, spotBuffer.buffer.handle, spotBuffer.buffer.allocation);
    for (auto& object : objects) {
        vmaDestroyBuffer(context.allocator, object.uniform.handle, object.uniform.allocation);
    }
    vmaDestroyBuffer(context.allocator, indices.handle, indices.allocation);
    vmaDestroyBuffer(context.allocator, vertices.handle, vertices.allocation);
}

namespace {

void editColorPower(glm::vec3& color, float& power, float maxPower) {
    ImGui::ColorEdit3("Color", glm::value_ptr(color));
    ImGui::DragFloat("Intensity", &power, 0.05f, 0, maxPower, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}

void editAngles(glm::vec2& angles) {
    ImGui::DragFloat("Yaw", &angles.x, 0.5f, -180, 180, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
    ImGui::DragFloat("Pitch", &angles.y, 0.5f, -89, 89, "%.1f deg", ImGuiSliderFlags_AlwaysClamp);
}

void editPosition(glm::vec3& position) {
    ImGui::DragFloat3("Position", glm::value_ptr(position), 0.025f, -25, 25, "%.2f",
                      ImGuiSliderFlags_AlwaysClamp);
}

template<typename Light, typename GpuLight, typename Edit>
void editLightList(const char* type, std::vector<Light>& lights, Edit edit) {
    ImGui::PushID(type);
    ImGui::SeparatorText(type);
    ImGui::BeginDisabled(lights.size() >= maxStorageRange / sizeof(GpuLight));
    if (ImGui::Button("Add light")) {
        lights.emplace_back();
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Text("%zu active", lights.size());

    for (size_t i = 0; i < lights.size(); ++i) {
        ImGui::PushID(static_cast<int>(i));
        const auto label = std::string(type) + " " + std::to_string(i + 1);
        bool remove = false;
        if (ImGui::TreeNodeEx(label.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushItemWidth(-100);
            auto& light = lights[i];
            editPosition(light.position);
            editColorPower(light.color, light.power, 100);
            edit(light);
            ImGui::PopItemWidth();
            remove = ImGui::Button("Remove light");
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (remove) {
            lights.erase(lights.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    ImGui::PopID();
}

void updateLightBuffers() {
    std::vector<PointGpu> pointData;
    pointData.reserve(points.size());
    for (const auto& light : points) {
        pointData.push_back({glm::vec4(light.position, 0), glm::vec4(light.color, light.power)});
    }
    std::vector<SpotGpu> spotData;
    spotData.reserve(spots.size());
    for (const auto& light : spots) {
        spotData.push_back({glm::vec4(light.position, 0), glm::vec4(light.color, light.power),
                            glm::vec4(direction(light.angles), std::cos(glm::radians(light.inner))),
                            glm::vec4(std::cos(glm::radians(light.outer)), 0, 0, 0)});
    }
    uploadLights(pointBuffer, 1, pointData);
    uploadLights(spotBuffer, 2, spotData);
}

void drawMarkers(VkCommandBuffer cmd) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline);
    const auto drawBulb = [cmd](const auto& light) {
        const auto transform = glm::scale(glm::translate(glm::mat4(1), light.position),
                                          glm::vec3(0.10f));
        const Marker marker{transform, glm::vec4(light.color, 0)};
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(marker), &marker);
        vkCmdDrawIndexed(cmd, indexCount, 1, 0, 0, 0);
    };
    for (const auto& light : points) {
        drawBulb(light);
    }
    for (const auto& light : spots) {
        drawBulb(light);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, conePipeline);
    for (const auto& light : spots) {
        const auto forward = direction(light.angles);
        const auto right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
        const auto up = glm::cross(right, forward);
        const float length = 1.35f;
        const float radius = length * std::tan(glm::radians(light.outer));
        const glm::mat4 transform{glm::vec4(right * radius, 0), glm::vec4(up * radius, 0),
                                  glm::vec4(forward * length, 0), glm::vec4(light.position, 1)};
        const Marker marker{transform, glm::vec4(0.95f, 0.95f, 0.95f, 1)};
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(marker), &marker);
        vkCmdDraw(cmd, 2 * (24 + 4 + 1), 1, 0, 0);
    }
}

} // namespace

void update([[maybe_unused]] double time) {
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize({panelWidth, ImGui::GetIO().DisplaySize.y});
    ImGui::Begin("Camera and lighting", nullptr, ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);

    ImGui::Text("Sphere mesh: %u vertices / %u triangles", unsigned(vertexCount), indexCount / 3);
    ImGui::Checkbox("Show light markers", &showMarkers);
    if (ImGui::BeginTabBar("Controls")) {
        if (ImGui::BeginTabItem("Camera")) {
            editPosition(cameraPosition);
            editAngles(cameraAngles);
            ImGui::SliderFloat("Vertical FOV", &fov, 20, 100, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::Button("Reset camera")) {
                cameraPosition = {0, 0.95f, 7.3f};
                cameraAngles = {0, -7.5f};
                fov = 43;
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Materials")) {
            ImGui::Combo("Object", &selected, "Sphere 1\0Sphere 2\0");
            auto& object = objects[selected];
            ImGui::ColorEdit3("Albedo", glm::value_ptr(object.albedo));
            ImGui::ColorEdit3("Specular color", glm::value_ptr(object.specular));
            ImGui::SliderFloat("Shininess", &object.shininess, 1, 256, "%.0f",
                               ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            ImGui::SeparatorText("Transform");
            editPosition(object.position);
            ImGui::DragFloat3("Rotation", glm::value_ptr(object.rotation), 0.5f, -180, 180, "%.0f deg",
                              ImGuiSliderFlags_AlwaysClamp);
            ImGui::DragFloat3("Scale", glm::value_ptr(object.scale), 0.01f, 0.15f, 3, "%.2f",
                              ImGuiSliderFlags_AlwaysClamp);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Lights")) {
            ImGui::PushID("Ambient");
            ImGui::SeparatorText("Ambient");
            editColorPower(ambientColor, ambientPower, 4);
            ImGui::PopID();
            ImGui::PushID("Directional");
            ImGui::SeparatorText("Directional");
            editAngles(sunAngles);
            editColorPower(sunColor, sunPower, 20);
            ImGui::PopID();
            editLightList<PointLight, PointGpu>("Point", points, [](PointLight&) {});
            editLightList<SpotLight, SpotGpu>("Spot", spots, [](SpotLight& spot) {
                editAngles(spot.angles);
                ImGui::SliderFloat("Inner angle", &spot.inner, 0, spot.outer, "%.1f deg",
                                   ImGuiSliderFlags_AlwaysClamp);
                ImGui::SliderFloat("Outer angle", &spot.outer, std::max(spot.inner, 1.0f), 80, "%.1f deg",
                                   ImGuiSliderFlags_AlwaysClamp);
            });
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

void render(const graphics::internal::FrameData& frame) {
    const auto extent = context.swapchain_extent;
    const auto margin = static_cast<uint32_t>(panelWidth * ImGui::GetIO().DisplayFramebufferScale.x);
    const uint32_t left = extent.width > margin ? margin : 0;
    const float width = static_cast<float>(extent.width - left);
    const float screenHeight = static_cast<float>(extent.height);
    glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(fov), width / screenHeight, 0.05f, 100.0f);
    proj[1][1] *= -1;
    const glm::mat4 view = glm::lookAt(cameraPosition, cameraPosition + direction(cameraAngles),
                                     glm::vec3(0, 1, 0));

    // prepare() waited for the previous frame before any writes or descriptor updates.
    const SceneUniform scene{proj * view, glm::vec4(cameraPosition, 1),
                             glm::vec4(ambientColor, ambientPower),
                             glm::vec4(direction(sunAngles), 0), glm::vec4(sunColor, sunPower),
                             glm::uvec4(points.size(), spots.size(), 0, 0)};
    writeBuffer(sceneUniform, &scene, sizeof(scene));
    updateLightBuffers();
    for (const auto& object : objects) {
        const auto transform = modelMatrix(object);
        const MaterialUniform uniform{transform, glm::inverseTranspose(transform),
                                      glm::vec4(object.albedo, 1),
                                      glm::vec4(object.specular, object.shininess)};
        writeBuffer(object.uniform, &uniform, sizeof(uniform));
    }

    const auto cmd = frame.command_buffer;
    const VkCommandBufferBeginInfo begin{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
    const VkClearValue clears[] = {
        {.color = {{0.013f, 0.020f, 0.033f, 1}}},
        {.depthStencil = {1, 0}},
    };
    const VkRenderPassBeginInfo pass{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass, .framebuffer = frame.framebuffer,
        .renderArea = {{0, 0}, extent}, .clearValueCount = 2, .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{static_cast<float>(left), 0, width, screenHeight, 0, 1};
    const VkRect2D scissor{{static_cast<int32_t>(left), 0}, {extent.width - left, extent.height}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    constexpr VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.handle, &offset);
    vkCmdBindIndexBuffer(cmd, indices.handle, 0, VK_INDEX_TYPE_UINT16);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 1, &sceneSet, 0, nullptr);
    for (const auto& object : objects) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                1, 1, &object.set, 0, nullptr);
        vkCmdDrawIndexed(cmd, indexCount, 1, 0, 0, 0);
    }
    if (showMarkers) {
        drawMarkers(cmd);
    }
    vkCmdEndRenderPass(cmd);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
}

} // namespace application
