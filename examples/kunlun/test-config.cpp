#include "../../ggml/src/ggml-kunlun/config.h"
#include "ggml-alloc.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

using kunlun::Q4Layout;
using kunlun::Q4Plan;

static void check_test(bool ok, int line) {
    if (!ok) throw std::runtime_error("configuration test failed at " + std::to_string(line));
}
#define EXPECT(expr) check_test((expr), __LINE__)

static std::map<std::string,std::string> options;
static const char * read_option(const char * name) {
    auto it = options.find(name);
    return it == options.end() ? nullptr : it->second.c_str();
}

static void host_test() {
    const auto & device = kunlun::device_config();
    EXPECT(device.hbm_limit == (8064ULL << 20) && device.l3_limit == (16ULL << 20));
    kunlun::DeviceConfig changed = device;
    changed.hbm_limit = 1;
    EXPECT(kunlun::device_config(&changed).hbm_limit == (8064ULL << 20));
    auto w = kunlun::WeightConfig::parse(read_option);
    auto b = ggml_kunlun::BackendConfig::parse(read_option);
    EXPECT(w.v7 && w.w8_pp && !w.pp_w4 && !w.pp_w8 && w.max_nmse == 0.02);
    EXPECT(b.flash && b.rope && b.attention && b.swiglu && b.tp && b.fast_m1 && b.fast_pp);
    options = {{"KUNLUN_PP_W4","1"}, {"KUNLUN_PP_W4_MODE","gu_2_28"},
               {"GGML_KUNLUN_ATTENTION","tg"}, {"GGML_KUNLUN_SWIGLU","pp"},
               {"GGML_KUNLUN_FLASH","no"}, {"GGML_KUNLUN_ROPE","0"},
               {"GGML_KUNLUN_ROW_PIPELINE","0"}, {"GGML_KUNLUN_TP_GROUP","0"},
               {"KUNLUN_PP_FAST","0"}, {"KUNLUN_M1_FAST","0"}};
    w = kunlun::WeightConfig::parse(read_option);
    b = ggml_kunlun::BackendConfig::parse(read_option);
    EXPECT(w.pp_w4 && w.mode == "gu_2_28");
    EXPECT(b.attention_tg && b.swiglu_pp && !b.flash && !b.rope);
    EXPECT(!b.row_pipeline && !b.tp_group && !b.fast_m1 && !b.fast_pp);
    for (int layer : {1,2,28,29}) {
        std::string base = "blk." + std::to_string(layer);
        for (const char * proj : {".ffn_gate.weight",".ffn_up.weight"}) {
            Q4Plan p(w,4096,11008,(base+proj).c_str());
            EXPECT((p.requested() == Q4Layout::pp4) == (layer == 2 || layer == 28));
        }
        EXPECT(Q4Plan(w,11008,4096,(base+".ffn_down.weight").c_str()).requested() != Q4Layout::pp4);
    }
    options["KUNLUN_PP_W4_MAX_L"] = "-1";
    EXPECT(Q4Plan(kunlun::WeightConfig::parse(read_option),4096,11008,
                  "blk.2.ffn_gate.weight").requested() != Q4Layout::pp4);
    for (bool fallback : {false,true}) {
        w.pp_w8 = fallback;
        w.mode = "gud_2_28";
        const Q4Plan p(w,11008,4096,"blk.28.ffn_down.weight");
        const auto size = p.bytes();
        w.mode.clear();
        w.pp_w8 = !fallback;
        w.max_nmse = 1;
        EXPECT(p.requested() == Q4Layout::pp4 && p.bytes() == size);
        EXPECT(p.resolve(0.019) == Q4Layout::pp4 && p.resolve(0.02) == Q4Layout::pp4);
        bool rejected = false;
        try {
            EXPECT(p.resolve(0.021) == Q4Layout::pp8);
        } catch (const std::runtime_error & e) {
            rejected = std::strstr(e.what(),"NMSE") != nullptr;
            if (!rejected) throw;
            EXPECT(std::strstr(e.what(), "0.02") != nullptr);
        }
        EXPECT(rejected != fallback);
        w.max_nmse = 0.02;
    }
    options = {{"KUNLUN_V7_GEMV","0"},{"KUNLUN_W8_PP","0"},{"KUNLUN_PP_W4","0"}};
    w = kunlun::WeightConfig::parse(read_option);
    EXPECT(!w.v7 && !w.w8_pp && !w.pp_w4);
    EXPECT(Q4Plan(w,4096,4096,nullptr).requested() == Q4Layout::micro32);
    bool rejected = false;
    try { kunlun::CommonQ4Weight bad(0,Q4Plan(w,4096,4096,nullptr),&w,1); }
    catch (const std::invalid_argument &) { rejected = true; }
    EXPECT(rejected);
    auto saved = kunlun::default_weights().pp_w8;
    setenv("KUNLUN_PP_W8",saved ? "0" : "1",1);
    EXPECT(kunlun::WeightConfig::parse(kunlun::process_option).pp_w8 == saved);
    ggml_kunlun::Config config;
    config.weights.pp_w8 = !saved;
    {
        ggml_kunlun::ConfigScope scope(config);
        config.weights.pp_w8 = saved;
        EXPECT(kunlun::current_weights().pp_w8 != saved);
    }
    EXPECT(kunlun::current_weights().pp_w8 == saved);
    std::puts("PASS host: parse, process snapshot, scope, layers, size, NMSE boundaries, storage");
}

static void device_test() {
    auto * reg = ggml_backend_kunlun_reg();
    auto * device = ggml_backend_reg_dev_get(reg,0);
    using getter = const kunlun::CommonQ4Weight * (*)(const ggml_tensor *);
    auto get = (getter) ggml_backend_reg_get_proc_address(reg,"ggml_backend_kunlun_tp_weight_handle");
    EXPECT(get != nullptr);
    for (bool fallback : {false,true}) {
        ggml_kunlun::Config config;
        config.weights.pp_w4 = true;
        config.weights.pp_w8 = fallback;
        config.weights.mode = "gu_2_28";
        config.weights.max_nmse = 1e-9;
        ggml_kunlun::ConfigScope scope(config);
        auto * ctx = ggml_init({1024*1024,nullptr,true});
        auto * t = ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_0,4096,11008);
        ggml_set_name(t,"blk.2.ffn_gate.weight");
        auto * buft = ggml_backend_dev_buffer_type(device);
        const size_t bytes = ggml_backend_buft_get_alloc_size(buft,t);
        config.weights = {};
        EXPECT(bytes == size_t(4096)*11008/(fallback ? 1 : 2));
        auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
        EXPECT(buffer && !get(t));
        std::vector<unsigned char> raw(ggml_nbytes(t),0xf0);
        for (size_t i=0; i<raw.size(); i+=18) {
            raw[i] = 0;
            raw[i+1] = (i%36) ? 0x35 : 0x3c;
        }
        bool rejected = false;
        try { ggml_backend_tensor_set(t,raw.data(),0,raw.size()); }
        catch (const std::runtime_error & e) {
            if (!std::strstr(e.what(),"NMSE")) throw;
            rejected = true;
        }
        EXPECT(rejected != fallback);
        config.weights.pp_w8 = !fallback;
        config.weights.max_nmse = 1;
        if (fallback) EXPECT(get(t) && get(t)->effective() == Q4Layout::pp8);
        else EXPECT(!get(t));
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    std::puts("PASS PD0: frozen sizes, NMSE rejection without publication, reserved W8 fallback");
}

int main(int argc, char ** argv) {
    try {
        if (argc == 1) host_test();
        else if (argc == 2 && !std::strcmp(argv[1],"--device")) device_test();
        else return 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
    return 0;
}
