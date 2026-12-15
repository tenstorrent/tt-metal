#include <cstdint>
#include <ctime>
using Read = uint32_t (*)(uint32_t,uint32_t,uint32_t,uint64_t);
struct Point {uint64_t t; uint32_t c; uint32_t ns;};
static inline uint64_t now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000000000ull+t.tv_nsec;
}
extern "C" int sweep(Read read, int x, int y, int begin, int count, Point* out, int capacity, uint64_t deadline, int period_ns, const uint32_t* stop) {
    int n=0;
    while (!__atomic_load_n(stop,__ATOMIC_RELAXED) && n+count<=capacity && now_ns()<deadline) {
        uint64_t next=now_ns()+period_ns;
        for(int chip=begin;chip<begin+count;chip++){
            uint64_t t0=now_ns();
            uint32_t val=read(chip,x,y,0xFFB121F0);
            uint64_t t1=now_ns();
            out[n++]={(t1+t0)/2,val,static_cast<uint32_t>(t1-t0)};
        }
        if(period_ns) {
            timespec when{static_cast<time_t>(next/1000000000),static_cast<long>(next%1000000000)};
            clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&when,nullptr);
        }
    }
    return n;
}
