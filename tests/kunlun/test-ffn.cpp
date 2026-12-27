#include "ffn-fixture.h"

int main(int argc,char ** argv){
    ggml_kunlun::ConfigScope config(reference_config());
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    REQUIRE(argc>=3);int m=std::atoi(argv[2]);REQUIRE(m==1 || m==128);bool full=argc>3 && !std::strcmp(argv[3],"full");
    ModelData data(argv[1]);auto initial=hbm();Run single(data,m,false);auto sw=hbm();
    bool parts=argc>4 && !std::strcmp(argv[4],"single-parts");
    if(parts){std::vector<float> input(4096*m);for(size_t i=0;i<input.size();++i)input[i]=std::sin(i*0.017)*0.3f+std::cos(i*0.003)*0.1f;ggml_backend_tensor_set(single.x,input.data(),0,input.size()*4);Graph g(single,true);single_parts(single,g);std::puts("PASS Single parts");return 0;}
    Run tp(data,m,true);auto tw=hbm();
    std::printf("MEMORY weights+input single0=%zu single1=%zu tp0=%zu tp1=%zu\n",sw[0]-initial[0],sw[1]-initial[1],tw[0]-sw[0],tw[1]-sw[1]);
    if(m==1)verify_packed(tp);
    std::vector<float> x(4096*m);for(size_t i=0;i<x.size();++i)x[i]=std::sin(i*0.017)*0.3f+std::cos(i*0.003)*0.1f;
    for(auto * r:{&single,&tp})ggml_backend_tensor_set(r->x,x.data(),0,x.size()*4);
    Graph gs(single,full);auto sg=hbm();Graph gt(tp,full);auto tg=hbm();
    using Profile=ggml_kunlun_tp_profile (*)(ggml_backend_t);
    using QuantStats=kunlun::CommonQ4TPStatistics (*)(ggml_backend_t);
    auto profile=(Profile)ggml_backend_reg_get_proc_address(ggml_backend_kunlun_reg(),"ggml_backend_kunlun_tp_profile");
    auto quant_stats=(QuantStats)ggml_backend_reg_get_proc_address(ggml_backend_kunlun_reg(),"ggml_backend_kunlun_tp_quant_statistics");REQUIRE(profile && quant_stats);
    auto * simple0=ggml_backend_meta_simple_backend(tp.backend,0);
    constexpr double tolerance=0.001;
    std::vector<float> first;
    for(int rep=0;rep<3;++rep){auto before=kunlun::statistics();auto cpu=std::clock();double a=gs.compute();double scpu=1000.0*(std::clock()-cpu)/CLOCKS_PER_SEC;auto h_before=hbm();auto p0=profile(simple0);auto q0=quant_stats(simple0);cpu=std::clock();double b=gt.compute();double tcpu=1000.0*(std::clock()-cpu)/CLOCKS_PER_SEC;auto after=kunlun::statistics();auto p1=profile(simple0);auto q1=quant_stats(simple0);auto h_after=hbm();
        std::printf("TIME M=%d full=%d rep=%d single_ms=%.6f tp_ms=%.6f single_cpu_ms=%.6f tp_cpu_ms=%.6f p2p=%zu bytes=%zu hbm0=%zu hbm1=%zu\n",m,(int)full,rep,a,b,scpu,tcpu,after.peer_copies-before.peer_copies,after.peer_bytes-before.peer_bytes,h_after[0],h_after[1]);
        for(int phase=0;phase<TP_PHASE_COUNT;++phase)std::printf("PHASE M=%d rep=%d phase=%d wall_ms=%.6f calls=%llu\n",m,rep,phase,(p1.ns[phase]-p0.ns[phase])/1e6,(unsigned long long)(p1.calls[phase]-p0.calls[phase]));
        std::printf("CONTROL M=%d rep=%d finish_wait_ms=%.6f max_ms=%.6f quant_prepare_ms=%.6f quant_wait_ms=%.6f max_calls=%llu max_p2p=%llu max_bytes=%llu pair=%llu\n",m,rep,(p1.finish_wait_ns-p0.finish_wait_ns)/1e6,(q1.max_ns-q0.max_ns)/1e6,(q1.prepare_ns-q0.prepare_ns)/1e6,(q1.wait_ns-q0.wait_ns)/1e6,(unsigned long long)(q1.max_collectives-q0.max_collectives),(unsigned long long)(q1.peer_copies-q0.peer_copies),(unsigned long long)(q1.peer_bytes-q0.peer_bytes),(unsigned long long)(p1.pair_calls-p0.pair_calls));
        if(!rep)std::printf("MEMORY estimated_TP_owned0=%zu estimated_TP_owned1=%zu (weights+input+graph+compute-delta; excludes shared L3)\n",(tw[0]-sw[0])+(tg[0]-sg[0])+(h_after[0]-h_before[0]),(tw[1]-sw[1])+(tg[1]-sg[1])+(h_after[1]-h_before[1]));
        compare("Gate",read(gt.gate),read(gs.gate));compare("Up",read(gt.up),read(gs.up));if(full){compare("SwiGLU",read(gt.glu),read(gs.glu));for(int d=0;d<2;++d)compare("Down",read(ggml_backend_meta_tensor_child(gt.down,d)),read(gs.down),tolerance);REQUIRE(read(ggml_backend_meta_tensor_child(gt.down,0))==read(ggml_backend_meta_tensor_child(gt.down,1)));auto result=read(gt.out);compare("FFN+residual",result,read(gs.out),tolerance);if(rep)REQUIRE(std::memcmp(result.data(),first.data(),result.size()*4)==0);else first=result;}}
    if(full && std::getenv("K200_TEST_TP_TRANSPORT_CHECK")) {
        auto a=transport();gt.compute();auto b=transport();
        constexpr bool local=false;
        const unsigned long long calls=local?2:(m==1?6:4),bytes=local?2ull*4096*m*4:(m==1?34816:4292608);
        REQUIRE(b[0]-a[0]==calls && b[1]-a[1]==bytes && b[2]==a[2] && b[3]==a[3]);
        std::printf("PASS warm FFN driver SSE calls=%llu bytes=%llu Host calls=0 bytes=0\n",calls,bytes);
    }
    constexpr bool global=true;
    if(full && global){verify_graph_quant(tp,gt);partial_guards(tp,gt);quant_edges(m);if(m==1)cpu_reference(data,x,gt);}
    if(full){
        for(size_t i=0;i<x.size();++i)x[i]=std::cos(i*0.023+0.5)*0.2f;
        for(auto * r:{&single,&tp})ggml_backend_tensor_set(r->x,x.data(),0,x.size()*4);
        {Graph next_single(single,true),next_tp(tp,true);next_single.compute();next_tp.compute();compare("rebuilt graph + new input",read(next_tp.out),read(next_single.out),tolerance);REQUIRE(read(next_tp.out)!=first);if(global)verify_graph_quant(tp,next_tp);}
        ggml_tensor invalid=*gt.down;invalid.ne[0]--;REQUIRE(!ggml_backend_supports_op(tp.backend,&invalid));
        std::puts("PASS input generation / graph rebuild / allocation / invalid-shape probe");
    }
    std::puts("PASS FFN stage");
}
