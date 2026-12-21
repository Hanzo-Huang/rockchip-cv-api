#include "yolo26.h"
#include "image_utils.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;
constexpr int input_side = 640;
constexpr int input_bytes = input_side * input_side * 3;
constexpr int output_count = 6;

void check(int status, const char* operation)
{
    if (status != RKNN3_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

double elapsed_ms(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Detector {
    rknn_app_context_t model{};
    rknn3_tensor input{};
    rknn3_tensor outputs[output_count]{};
    rknn3_tensor_attr input_attr{};
    rknn3_tensor_attr output_attrs[output_count]{};

    ~Detector()
    {
        for (const auto& output : outputs) {
            if (output.mem) {
                rknn3_destroy_mem(model.rknn_ctx, output.mem);
            }
        }
        if (input.mem) {
            rknn3_destroy_mem(model.rknn_ctx, input.mem);
        }
        if (model.rknn_ctx) {
            rknn3_destroy(model.rknn_ctx);
        }
    }

    void bind(rknn3_tensor& tensor, rknn3_tensor_attr& attr, size_t bytes)
    {
        if (attr.aligned_size < bytes) {
            throw std::runtime_error("RKNN3 tensor buffer is smaller than its logical shape");
        }
        tensor.attr = &attr;
        tensor.mem = rknn3_create_mem(model.rknn_ctx, attr.aligned_size, attr.core_id,
                                      RKNN3_FLAG_MEMORY_CACHEABLE);
        if (!tensor.mem || !tensor.mem->virt_addr) {
            throw std::runtime_error("Could not allocate RKNN3 tensor memory");
        }
    }

    void load(const char* graph, const char* weights)
    {
        check(rknn3_init(&model.rknn_ctx, nullptr), "rknn3_init");
        check(rknn3_load_model_from_path(model.rknn_ctx, graph, weights), "rknn3_load_model_from_path");
        rknn3_config config{};
        config.run_core_mask = 1;
        check(rknn3_model_init(model.rknn_ctx, &config), "rknn3_model_init");

        check(rknn3_query(model.rknn_ctx, RKNN3_QUERY_IN_OUT_NUM, &model.io_num,
                          sizeof(model.io_num)), "query tensor count");
        if (model.io_num.n_input != 1 || model.io_num.n_output != output_count) {
            throw std::runtime_error("Expected one RGB input and six YOLO26 output heads");
        }
        check(rknn3_query(model.rknn_ctx, RKNN3_QUERY_INPUT_ATTR, &input_attr,
                          sizeof(input_attr)), "query input");
        const auto* shape = input_attr.shape;
        if (input_attr.n_dims != 4 || input_attr.layout != RKNN3_TENSOR_NHWC ||
            input_attr.dtype != RKNN3_TENSOR_UINT8 || shape[0] != 1 ||
            shape[1] != input_side || shape[2] != input_side || shape[3] != 3) {
            throw std::runtime_error("Expected uint8 RGB input [1,640,640,3]");
        }
        bind(input, input_attr, input_bytes);

        for (int index = 0; index < output_count; ++index) {
            auto& attr = output_attrs[index];
            attr.index = index;
            check(rknn3_query(model.rknn_ctx, RKNN3_QUERY_OUTPUT_ATTR, &attr,
                              sizeof(attr)), "query output");
            unsigned grid = 80 >> (index / 2);
            unsigned channels = index % 2 == 0 ? 4 : 80;
            if (attr.n_dims != 4 || attr.layout != RKNN3_TENSOR_NCHW ||
                attr.dtype != RKNN3_TENSOR_INT8 ||
                attr.qnt_type != RKNN3_TENSOR_PER_LAYER_ASYMMETRIC ||
                attr.shape[0] != 1 || attr.shape[1] != channels ||
                attr.shape[2] != grid || attr.shape[3] != grid) {
                throw std::runtime_error("Unexpected YOLO26 output layout for head " +
                                         std::to_string(index) + ": " + attr.name);
            }
            bind(outputs[index], attr, channels * grid * grid);
        }
        model.inputs = &input;
        model.outputs = outputs;
        model.model_width = input_side;
        model.model_height = input_side;
        model.model_channel = 3;
        model.is_quant = true;
    }
};

void report(char* error, size_t error_size, const std::exception& exception)
{
    std::snprintf(error, error_size, "%s", exception.what());
}
}

extern "C" Detector* rk3572_open(const char* graph, const char* weights,
                                  char* error, size_t error_size)
{
    try {
        auto detector = std::make_unique<Detector>();
        detector->load(graph, weights);
        return detector.release();
    } catch (const std::exception& exception) {
        report(error, error_size, exception);
        return nullptr;
    }
}

extern "C" int rk3572_predict(Detector* detector, const uint8_t* rgb, float confidence,
                              float iou, object_detect_result_list* result, double* timing,
                              char* error, size_t error_size)
{
    try {
        auto& model = detector->model;
        auto start = Clock::now();
        std::memcpy(detector->input.mem->virt_addr, rgb, input_bytes);
        check(rknn3_mem_sync(model.rknn_ctx, detector->input.mem, RKNN3_MEMORY_SYNC_TO_DEVICE),
              "sync input");
        timing[0] = elapsed_ms(start);

        start = Clock::now();
        check(rknn3_run(model.rknn_ctx, model.inputs, 1, model.outputs, output_count), "rknn3_run");
        timing[1] = elapsed_ms(start);

        start = Clock::now();
        for (auto& output : detector->outputs) {
            check(rknn3_mem_sync(model.rknn_ctx, output.mem, RKNN3_MEMORY_SYNC_FROM_DEVICE),
                  "sync output");
        }
        timing[2] = elapsed_ms(start);

        start = Clock::now();
        letterbox_t identity{};
        identity.scale = 1.0f;
        if (confidence == 1.0f) {
            result->count = 0;
        } else {
            // The upstream logit cutoff takes a logarithm of the probability.
            float cutoff = confidence > 0 ? confidence : 1e-12f;
            check(post_process(&model, model.outputs, &identity, cutoff, iou, result), "decode YOLO26");
        }
        timing[3] = elapsed_ms(start);
        return 0;
    } catch (const std::exception& exception) {
        report(error, error_size, exception);
        return -1;
    }
}

extern "C" void rk3572_close(Detector* detector)
{
    delete detector;
}
