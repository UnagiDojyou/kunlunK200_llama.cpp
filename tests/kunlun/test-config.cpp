#include "../../ggml/src/ggml-backend-policy.h"
#include "../../ggml/src/ggml-kunlun/config.h"
#include "ggml-alloc.h"
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>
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
    kunlun::DeviceConfig first;
    first.trace = 2;
    const auto & device = kunlun::device_config(&first);
    EXPECT(device.trace == 2); // No profiler may freeze settings at library load.
    EXPECT(device.hbm_limit == (8064ULL << 20) && device.l3_limit == (16ULL << 20));
    kunlun::DeviceConfig changed = device;
    changed.hbm_limit = 1;
    EXPECT(kunlun::device_config(&changed).hbm_limit == (8064ULL << 20));
    using P = kunlun::WeightProfile;
    using ggml_kunlun::Config;
    const auto defaults = Config::parse(read_option);
    EXPECT(defaults.weights.profile == P::v7 && defaults.trace == 0 && defaults.error.empty());
    EXPECT(!defaults.weights.allow_w8_fallback);
    const auto & b = defaults.backend;
    EXPECT(b.flash && b.rope && b.attention && b.swiglu && b.tp && b.fast_m1 && b.fast_pp);
    for (auto entry : std::map<std::string,P>{{"v7",P::v7},{"ref",P::ref},{"w8",P::w8},{"gu",P::gu},{"gud",P::gud}}) {
        options = {{"GGML_KUNLUN_WEIGHT_PROFILE",entry.first}};
        const auto c = Config::parse(read_option);
        EXPECT(c.error.empty() && c.weights.profile == entry.second);
    }
    options = {{"GGML_KUNLUN_WEIGHT_PROFILE","invalid"}};
    EXPECT(!Config::parse(read_option).error.empty());
    options = {{"GGML_KUNLUN_ATTENTION","tg"}, {"GGML_KUNLUN_SWIGLU","pp"},
               {"GGML_KUNLUN_FLASH","0"}, {"GGML_KUNLUN_ROPE","0"}};
    for (int i=0; i<=3; ++i) {
        options["GGML_KUNLUN_TRACE"] = std::to_string(i);
        const auto c = Config::parse(read_option);
        EXPECT(c.backend.attention_tg && c.backend.swiglu_pp && !c.backend.flash && !c.backend.rope);
        EXPECT(i == 3 ? !c.error.empty() : c.error.empty() && c.trace == i);
    }
    auto w = defaults.weights;
    for (P profile : {P::gu,P::gud}) {
        w.profile = profile;
        for (int layer : {1,2,28,29}) {
            for (std::string role : {"gate","up","down"}) {
                const bool down = role == "down";
                const auto name = "blk." + std::to_string(layer) + ".ffn_" + role + ".weight";
                Q4Plan p(w, down ? 11008 : 4096, down ? 4096 : 11008, name.c_str());
                Q4Plan half(w, down ? 5504 : 4096, down ? 4096 : 5504, name.c_str());
                EXPECT((half.requested() == Q4Layout::pp4) == (p.requested() == Q4Layout::pp4));
                EXPECT(half.bytes() > 0);
                EXPECT((p.requested() == Q4Layout::pp4) ==
                       ((layer == 2 || layer == 28) && (!down || profile == P::gud)));
            }
        }
        EXPECT(Q4Plan(w,4096,11008,nullptr).requested() != Q4Layout::pp4);
        EXPECT(Q4Plan(w,4096,11008,"blk.02.ffn_gate.weight").requested() != Q4Layout::pp4);
        EXPECT(Q4Plan(w,4096,4096,"blk.2.ffn_gate.weight").requested() != Q4Layout::pp4);
        for (bool fallback : {false,true}) {
            auto cfg = w;
            cfg.allow_w8_fallback = fallback;
            const Q4Plan p(cfg,4096,11008,"blk.2.ffn_up.weight");
            const auto size = p.bytes();
            cfg = {};
            EXPECT(p.requested() == Q4Layout::pp4 && p.bytes() == size);
            EXPECT(size == size_t(4096)*11008/(fallback ? 1 : 2));
            if (fallback) {
                alignas(256) unsigned char storage[256] = {};
                bool insufficient = false;
                try { kunlun::CommonQ4Weight bad(0,p,storage,sizeof(storage)); }
                catch (const std::invalid_argument & e) {
                    insufficient = std::strstr(e.what(),"insufficient") != nullptr;
                }
                EXPECT(insufficient);
            }
            EXPECT(p.resolve(std::nextafter(0.02,0.0)) == Q4Layout::pp4);
            EXPECT(p.resolve(0.02) == Q4Layout::pp4);
            bool rejected = false;
            try { EXPECT(p.resolve(std::nextafter(0.02,1.0)) == Q4Layout::pp8); }
            catch (const std::runtime_error & e) {
                if (!std::strstr(e.what(),"NMSE")) throw;
                rejected = true;
                EXPECT(std::strstr(e.what(),"0.02"));
            }
            EXPECT(rejected != fallback);
            for (double bad : {-1.0, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
                bool invalid = false;
                try { p.resolve(bad); }
                catch (const std::runtime_error & e) {
                    invalid = std::strstr(e.what(),"invalid W4 NMSE") != nullptr;
                }
                EXPECT(invalid);
            }
        }
    }
    w.profile = P::w8;
    EXPECT(Q4Plan(w,4096,4096,nullptr).requested() == Q4Layout::pp8);
    EXPECT(Q4Plan(w,4096,2048,nullptr).requested() != Q4Layout::pp8);
    w.profile = P::ref;
    EXPECT(Q4Plan(w,4096,4096,nullptr).requested() == Q4Layout::micro32);
    bool rejected = false;
    try { kunlun::CommonQ4Weight bad(0,Q4Plan(w,4096,4096,nullptr),&w,1); }
    catch (const std::invalid_argument &) { rejected = true; }
    EXPECT(rejected);
    const auto saved = Config::defaults().weights.profile;
    setenv("GGML_KUNLUN_WEIGHT_PROFILE",saved == P::w8 ? "v7" : "w8",1);
    EXPECT(Config::defaults().weights.profile == saved);
    Config config;
    config.weights.profile = P::w8;
    {
        ggml_kunlun::ConfigScope scope(config);
        EXPECT(kunlun::current_weights().pp_w8());
    }
    EXPECT(kunlun::current_weights().profile == kunlun::default_weights().profile);
    std::puts("PASS host: parse, process snapshot, scope, layers, size, NMSE boundaries, storage");
}

static void group_policy_test(ggml_backend_reg_t reg) {
    auto * first = ggml_backend_reg_dev_get(reg, 0);
    auto * second = ggml_backend_reg_dev_get(reg, 1);
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const ggml_backend_dev_t pair[] = {first, second};
    const ggml_backend_dev_t reverse[] = {second, first};
    const ggml_backend_dev_t mixed[] = {cpu, first};
    const auto * policy = ggml_device_policy(first);
    EXPECT(cpu && !ggml_device_policy(cpu));
    EXPECT(policy && policy == ggml_device_policy(second));
    EXPECT(!policy->validate_group(pair, 2) && policy->reuse_probes(pair, 2));
    EXPECT(policy->validate_group(reverse, 2) && !policy->reuse_probes(reverse, 2));
    EXPECT(policy->validate_group(mixed, 2) && !policy->reuse_probes(mixed, 2));
    EXPECT(policy->validate_group(pair, 1));
    using B = ggml_kunlun::BackendConfig;
    for (auto flag : {&B::tp, &B::tp_attention, &B::tp_ffn, &B::tp_group}) {
        ggml_kunlun::Config config;
        config.backend.*flag = false;
        ggml_kunlun::ConfigScope changed(config);
        const auto * reason = policy->validate_group(pair, 2);
        EXPECT(reason && std::strstr(reason, flag == &B::tp_group ? "grouped execution" : "TP executor"));
    }
    {
        ggml_kunlun::Config config;
        config.backend.tp_quantization = B::Quantization::local;
        ggml_kunlun::ConfigScope changed(config);
        const auto * reason = policy->validate_group(pair, 2);
        EXPECT(reason && std::strstr(reason, "GLOBAL"));
    }
    EXPECT(!policy->validate_group(pair, 2));
    ggml_execution_limits p = {0, 1, 512, 128, GGML_TYPE_F16, GGML_TYPE_F16, true, false};
    EXPECT(!policy->validate_context(p) && p.context == 1024);
    p.key = GGML_TYPE_F32;
    EXPECT(policy->validate_context(p));
    std::puts("PASS group: ordered pair, mixed/CPU isolation, TP/FFN/attention/group/GLOBAL, context");
}

static void device_test() {
    auto * reg = ggml_backend_kunlun_reg();
    EXPECT(kunlun::device_config().trace == ggml_kunlun::Config::defaults().trace);
    group_policy_test(reg);
    auto * device = ggml_backend_reg_dev_get(reg,0);
    using getter = const kunlun::CommonQ4Weight * (*)(const ggml_tensor *);
    auto get = (getter) ggml_backend_reg_get_proc_address(reg,"ggml_backend_kunlun_tp_weight_handle");
    EXPECT(get != nullptr);
    const char * name = "GGML_KUNLUN_WEIGHT_PROFILE";
    const char * previous = std::getenv(name);
    const bool had_profile = previous != nullptr;
    const std::string saved = previous ? previous : "";
    for (bool fallback : {false,true}) {
        EXPECT(setenv(name, "gu", 1) == 0);
        ggml_kunlun::Config config;
        config.weights.profile = kunlun::WeightProfile::gu;
        config.weights.allow_w8_fallback = fallback;
        ggml_kunlun::ConfigScope scope(config);
        auto * ctx = ggml_init({1024*1024,nullptr,true});
        auto * t = ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_0,4096,11008);
        ggml_set_name(t,"blk.2.ffn_gate.weight");
        auto * buft = ggml_backend_dev_buffer_type(device);
        const size_t bytes = ggml_backend_buft_get_alloc_size(buft,t);
        EXPECT(bytes == size_t(4096)*11008/(fallback ? 1 : 2));
        auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
        EXPECT(buffer && !get(t));
        std::vector<unsigned char> raw(ggml_nbytes(t),0xf0);
        for (size_t i=0; i<raw.size(); i+=18) {
            raw[i] = 0;
            // A single large block per row forces >2% error with a shared W4 scale.
            raw[i+1] = (i % (128*18)) ? 0x2c : 0x3c;
        }
        const kunlun::CommonQ4Weight * published = nullptr;
        {
            ggml_kunlun::Config other;
            other.weights.profile = kunlun::WeightProfile::v7;
            other.weights.allow_w8_fallback = !fallback;
            ggml_kunlun::ConfigScope changed(other);
            EXPECT(setenv(name, "v7", 1) == 0);
            EXPECT(kunlun::current_weights().profile == kunlun::WeightProfile::v7);
            EXPECT(kunlun::current_weights().allow_w8_fallback == !fallback);
            bool rejected = false;
            try { ggml_backend_tensor_set(t,raw.data(),0,raw.size()); }
            catch (const std::runtime_error & e) {
                if (!std::strstr(e.what(),"NMSE")) throw;
                rejected = true;
            }
            EXPECT(rejected != fallback);
            published = get(t);
            if (fallback) EXPECT(published && published->effective() == Q4Layout::pp8);
            else EXPECT(!published);
        }
        EXPECT(kunlun::current_weights().profile == kunlun::WeightProfile::gu);
        EXPECT(kunlun::current_weights().allow_w8_fallback == fallback);
        EXPECT(get(t) == published);
        if (published) EXPECT(published->effective() == Q4Layout::pp8);
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    EXPECT((had_profile ? setenv(name, saved.c_str(), 1) : unsetenv(name)) == 0);
    std::puts("PASS PD0: nested scope, frozen sizes, NMSE rejection without publication, reserved W8 fallback");
}

static void capacity_test(const char * model) {
    kunlun::DeviceConfig device;
    device.trace = 1;
    device.hbm_limit = 64ULL << 20;
    EXPECT(kunlun::device_config(&device).hbm_limit == device.hbm_limit);
    llama_backend_init();
    ggml_kunlun::Config config;
    config.weights.profile = kunlun::WeightProfile::gu;
    config.weights.allow_w8_fallback = true;
    ggml_kunlun::ConfigScope scope(config);
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("KUNLUN0"),nullptr};
    EXPECT(devices[0] != nullptr);
    mp.devices = devices;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.n_gpu_layers = 99;
    auto * loaded = llama_model_load_from_file(model,mp);
    if (loaded) llama_model_free(loaded);
    EXPECT(!loaded && !kunlun::allocated_bytes(0));
    llama_backend_free();
    std::puts("PASS GU with W8 reservation: model rejected, no HBM leak");
}

int main(int argc, char ** argv) {
    try {
        if (argc == 1) host_test();
        else if (argc == 2 && !std::strcmp(argv[1],"--device")) device_test();
        else if (argc == 3 && !std::strcmp(argv[1],"--capacity")) capacity_test(argv[2]);
        else return 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
    return 0;
}
