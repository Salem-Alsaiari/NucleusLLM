#ifndef POOL_H
#define POOL_H

#include <cstddef>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

// Keeps freed large blocks to hand out again instead of returning them to
// the OS. Each fresh large block costs page faults (Windows gives back
// zeroed pages one at a time), about 0.15 ms per MB, and that work hardly
// runs in parallel; training allocates the same sizes every step, so after
// the first step almost every allocation is a reuse.
// shortcut: one global lock and no limit per size; fine for a few hundred
// large allocations per step, use per-thread caches if the lock shows up.
class BlockPool {
public:
    static constexpr std::size_t MIN_BYTES = 64 * 1024;  // smaller: plain new
    static constexpr std::size_t MAX_CACHED = std::size_t(2) << 30;  // 2 GB

    static void* take(std::size_t bytes) {
        if (bytes >= MIN_BYTES) {
            BlockPool& p = get();
            std::lock_guard<std::mutex> lock(p.mutex_);
            auto it = p.free_.find(bytes);
            if (it != p.free_.end() && !it->second.empty()) {
                void* block = it->second.back();
                it->second.pop_back();
                p.cached_ -= bytes;
                return block;
            }
        }
        return ::operator new(bytes);
    }

    static void give(void* block, std::size_t bytes) {
        if (bytes >= MIN_BYTES) {
            BlockPool& p = get();
            std::lock_guard<std::mutex> lock(p.mutex_);
            if (p.cached_ + bytes <= MAX_CACHED) {
                p.free_[bytes].push_back(block);
                p.cached_ += bytes;
                return;
            }
        }
        ::operator delete(block);
    }

private:
    std::mutex mutex_;
    std::unordered_map<std::size_t, std::vector<void*>> free_;  // size -> blocks
    std::size_t cached_ = 0;

    // Never destroyed: blocks may still be given back during program exit.
    static BlockPool& get() {
        static BlockPool* pool = new BlockPool;
        return *pool;
    }
};

// std::allocator replacement that goes through BlockPool.
template <typename T>
struct PoolAllocator {
    using value_type = T;
    PoolAllocator() = default;
    template <typename U> PoolAllocator(const PoolAllocator<U>&) {}
    T* allocate(std::size_t n) { return static_cast<T*>(BlockPool::take(n * sizeof(T))); }
    void deallocate(T* p, std::size_t n) { BlockPool::give(p, n * sizeof(T)); }
    template <typename U> bool operator==(const PoolAllocator<U>&) const { return true; }
};

#endif
