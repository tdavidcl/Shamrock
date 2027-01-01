// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamalgs/details/reduction/reduction.hpp"
#include "shamalgs/primitives/equals.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <type_traits>
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

void fill(sham::DeviceQueue &q, sham::DeviceBuffer<int> &f_a, int value) {

    sham::EventList depends_list;

    int *a = f_a.get_write_access(depends_list);

    sycl::event e = q.submit(depends_list, [&](sycl::handler &h) {
        h.parallel_for(sycl::range<1>(1000), [=](sycl::id<1> indx) {
            a[indx] = value;
        });
    });

    f_a.complete_event_state(e);
}

void add(
    sham::DeviceQueue &q,
    sham::DeviceBuffer<int> &f_a,
    sham::DeviceBuffer<int> &f_b,
    sham::DeviceBuffer<int> &f_c) {

    sham::EventList depends_list;

    const int *a = f_a.get_read_access(depends_list);
    const int *b = f_b.get_read_access(depends_list);
    int *c       = f_c.get_write_access(depends_list);

    sycl::event e = q.submit(depends_list, [&](sycl::handler &h) {
        h.parallel_for(sycl::range<1>(1000), [=](sycl::id<1> indx) {
            c[indx] = b[indx] + a[indx];
        });
    });

    f_a.complete_event_state(e);
    f_b.complete_event_state(e);
    f_c.complete_event_state(e);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:smalltaskgraph", 1) {

    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<int> a{1000, dev_sched};
    sham::DeviceBuffer<int> b{1000, dev_sched};
    sham::DeviceBuffer<int> c{1000, dev_sched};

    sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();

    fill(q, a, 77);
    fill(q, b, 33);

    add(q, a, b, c);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:copy_to_stdvec", 1) {
    using T = int;

    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // mock a vector
    std::vector<T> v1 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    sham::DeviceBuffer<T> b(v1.size(), dev_sched);
    b.copy_from_stdvec(v1);

    std::vector<T> v2 = b.copy_to_stdvec();

    REQUIRE_EQUAL(b.get_size(), v1.size());
    REQUIRE_EQUAL(v2.size(), v1.size());
    for (size_t i = 0; i < b.get_size(); ++i) {
        REQUIRE_EQUAL(v2[i], v1[i]);
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:fill", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // Create a device buffer with size 10
    sham::DeviceBuffer<int> buffer(10, dev_sched);

    // Fill the buffer with value 5
    buffer.fill(5);

    {
        std::vector<int> b = buffer.copy_to_stdvec();
        REQUIRE_EQUAL(b.size(), 10);

        // Check that the buffer is filled with the correct value
        for (int i = 0; i < 10; i++) {
            REQUIRE_EQUAL(b[i], 5);
        }
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:fill(with count)", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // Create a device buffer with size 10
    sham::DeviceBuffer<int> buffer(10, dev_sched);

    // Fill the buffer with value 5
    buffer.fill(0);

    // Fill the buffer with value 5, starting from index 2, with count 5
    buffer.fill(5, {2, 7});

    {
        std::vector<int> b = buffer.copy_to_stdvec();
        REQUIRE(b.size() == 10);

        // Check that the buffer is filled with the correct value
        for (int i = 0; i < 10; i++) {
            if (i >= 2 && i < 7) {
                REQUIRE_EQUAL(b[i], 5);
            } else {
                REQUIRE_EQUAL(b[i], 0);
            }
        }
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:fill(exception)", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // Create a device buffer with size 10
    sham::DeviceBuffer<int> buffer(10, dev_sched);

    // Try to fill the buffer with value 5, starting from index 15, with count 5
    REQUIRE_EXCEPTION_THROW(buffer.fill(5, {15, 20}), std::invalid_argument);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:fill_lambda", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // Create a device buffer with size 10
    sham::DeviceBuffer<int> buffer(10, dev_sched);

    // Fill the buffer with i^2
    buffer.fill_lambda([](size_t i) {
        return i * i;
    });

    {
        std::vector<int> b = buffer.copy_to_stdvec();
        REQUIRE_EQUAL(b.size(), 10);

        // Check that the buffer is filled with the correct value (i^2)
        for (int i = 0; i < 10; i++) {
            REQUIRE_EQUAL(b[i], i * i);
        }
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:fill_lambda(different size)", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // Create a device buffer with size 20
    sham::DeviceBuffer<int> buffer(20, dev_sched);

    // Fill the buffer with i^2
    buffer.fill_lambda([](size_t i) {
        return i * i;
    });

    {
        std::vector<int> b = buffer.copy_to_stdvec();
        REQUIRE_EQUAL(b.size(), 20);

        // Check that the buffer is filled with the correct value (i^2)
        for (int i = 0; i < 20; i++) {
            REQUIRE_EQUAL(b[i], i * i);
        }
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:fill_lambda(empty buffer)", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    // Create an empty device buffer
    sham::DeviceBuffer<int> buffer(0, dev_sched);

    // Fill the buffer with i^2 (should handle empty buffer gracefully)
    buffer.fill_lambda([](size_t i) {
        return i * i;
    });

    {
        std::vector<int> b = buffer.copy_to_stdvec();
        REQUIRE_EQUAL(b.size(), 0);
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:resize", 1) {

    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<int> a{1000, dev_sched};
    a.fill(77);

    a.resize(2000);

    REQUIRE(a.get_size() == 2000);
    REQUIRE(a.get_mem_usage() >= sizeof(int) * 2000);

    {
        std::vector<int> b = a.copy_to_stdvec();
        REQUIRE(b.size() == 2000);

        for (int i = 0; i < 1000; i++) {
            REQUIRE(b[i] == 77);
        }
    }

    a.resize(0);
    REQUIRE(a.get_size() == 0);
    REQUIRE(a.get_mem_usage() == 0);

    a.resize(1);
    REQUIRE(a.get_size() == 1);
    REQUIRE(a.get_mem_usage() >= sizeof(int));

    a.resize(0);
    REQUIRE(a.get_size() == 0);
    REQUIRE(a.get_mem_usage() == 0);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:copy_to_stdvec_idx_range", 1) {

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<int> buffer(10, dev_sched);
    std::vector<int> v1 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    buffer.copy_from_stdvec(v1);

    {
        std::vector<int> v2 = buffer.copy_to_stdvec_idx_range(2, 5);
        REQUIRE_EQUAL(v2.size(), 3);
        REQUIRE_EQUAL(v2[0], 2);
        REQUIRE_EQUAL(v2[1], 3);
        REQUIRE_EQUAL(v2[2], 4);
    }

    {
        std::vector<int> v2 = buffer.copy_to_stdvec_idx_range(0, 5);
        REQUIRE_EQUAL(v2.size(), 5);
        REQUIRE_EQUAL(v2[0], 0);
        REQUIRE_EQUAL(v2[1], 1);
        REQUIRE_EQUAL(v2[2], 2);
        REQUIRE_EQUAL(v2[3], 3);
        REQUIRE_EQUAL(v2[4], 4);
    }

    REQUIRE_EXCEPTION_THROW(
        [[maybe_unused]] auto _ = buffer.copy_to_stdvec_idx_range(5, 2), std::invalid_argument);
    REQUIRE_EXCEPTION_THROW(
        [[maybe_unused]] auto _ = buffer.copy_to_stdvec_idx_range(0, 11), std::invalid_argument);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:get_val_at_idx", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<int> buffer(10, dev_sched);
    std::vector<int> init_values = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

    buffer.copy_from_stdvec(init_values);

    for (size_t i = 0; i < init_values.size(); ++i) {
        REQUIRE_EQUAL(buffer.get_val_at_idx(i), init_values[i]);
    }

    REQUIRE_EXCEPTION_THROW(buffer.get_val_at_idx(10), std::invalid_argument);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:set_val_at_idx", 1) {
    std::shared_ptr<sham::DeviceScheduler> dev_sched
        = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<int> buffer(10, dev_sched);
    std::vector<int> init_values     = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<int> expected_values = {0, 5, 2, 3, 4, 5, 6, 7, 8, 9};

    buffer.copy_from_stdvec(init_values);

    buffer.set_val_at_idx(1, 5);

    REQUIRE_EQUAL(buffer.copy_to_stdvec(), expected_values);

    REQUIRE_EXCEPTION_THROW(buffer.set_val_at_idx(10, 5), std::invalid_argument);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:append", 1) {
    using T        = int;
    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    // Case 1: Append non-empty to non-empty
    std::vector<T> v1 = {1, 2, 3};
    std::vector<T> v2 = {4, 5};
    sham::DeviceBuffer<T> buf1(v1.size(), dev_sched);
    sham::DeviceBuffer<T> buf2(v2.size(), dev_sched);
    buf1.copy_from_stdvec(v1);
    buf2.copy_from_stdvec(v2);
    buf1.append(buf2);
    std::vector<T> expected1 = {1, 2, 3, 4, 5};
    REQUIRE_EQUAL(buf1.copy_to_stdvec(), expected1);

    // Case 2: Append non-empty to empty
    sham::DeviceBuffer<T> buf_empty(0, dev_sched);
    sham::DeviceBuffer<T> buf3(v2.size(), dev_sched);
    buf3.copy_from_stdvec(v2);
    buf_empty.append(buf3);
    REQUIRE_EQUAL(buf_empty.copy_to_stdvec(), v2);

    // Case 3: Append empty to non-empty
    sham::DeviceBuffer<T> buf4(v1.size(), dev_sched);
    buf4.copy_from_stdvec(v1);
    sham::DeviceBuffer<T> buf_empty2(0, dev_sched);
    buf4.append(buf_empty2);
    REQUIRE_EQUAL(buf4.copy_to_stdvec(), v1);

    // Case 4: Append empty to empty
    sham::DeviceBuffer<T> buf_empty3(0, dev_sched);
    sham::DeviceBuffer<T> buf_empty4(0, dev_sched);
    buf_empty3.append(buf_empty4);
    REQUIRE(buf_empty3.copy_to_stdvec().empty());

    // Case 5: Append to self
    sham::DeviceBuffer<T> buf5(v1.size(), dev_sched);
    buf5.copy_from_stdvec(v1);
    REQUIRE_EXCEPTION_THROW(buf5.append(buf5), std::invalid_argument);
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:copy_range", 1) {
    using T        = int;
    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    {
        // Test basic range copy functionality
        std::vector<T> source_data = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(5, dev_sched);
        source_buffer.copy_range(2, 7, dest_buffer);

        std::vector<T> expected = {2, 3, 4, 5, 6};
        std::vector<T> result   = dest_buffer.copy_to_stdvec();
        REQUIRE_EQUAL(result, expected);
    }

    {
        // Test copy from beginning of buffer
        std::vector<T> source_data = {10, 20, 30, 40, 50};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(3, dev_sched);
        source_buffer.copy_range(0, 3, dest_buffer);

        std::vector<T> expected = {10, 20, 30};
        std::vector<T> result   = dest_buffer.copy_to_stdvec();
        REQUIRE_EQUAL(result, expected);
    }

    {
        // Test copy to end of buffer
        std::vector<T> source_data = {100, 200, 300, 400, 500};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(3, dev_sched);
        source_buffer.copy_range(2, 5, dest_buffer);

        std::vector<T> expected = {300, 400, 500};
        std::vector<T> result   = dest_buffer.copy_to_stdvec();
        REQUIRE_EQUAL(result, expected);
    }

    {
        // Test copy single element
        std::vector<T> source_data = {42, 99, 123};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(1, dev_sched);
        source_buffer.copy_range(1, 2, dest_buffer);

        std::vector<T> expected = {99};
        std::vector<T> result   = dest_buffer.copy_to_stdvec();
        REQUIRE_EQUAL(result, expected);
    }

    {
        // Test copy empty range (begin == end)
        std::vector<T> source_data = {1, 2, 3, 4, 5};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(3, dev_sched);
        dest_buffer.fill(999); // Fill with sentinel value

        source_buffer.copy_range(2, 2, dest_buffer); // Should not modify dest_buffer

        std::vector<T> expected = {999, 999, 999};
        std::vector<T> result   = dest_buffer.copy_to_stdvec();
        REQUIRE_EQUAL(result, expected);
    }

    {
        // Test exception for invalid range (begin > end)
        std::vector<T> source_data = {1, 2, 3};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(2, dev_sched);
        REQUIRE_EXCEPTION_THROW(source_buffer.copy_range(3, 1, dest_buffer), std::invalid_argument);
    }

    {
        // Test exception for destination buffer too small
        std::vector<T> source_data = {1, 2, 3, 4, 5};
        sham::DeviceBuffer<T> source_buffer(source_data.size(), dev_sched);
        source_buffer.copy_from_stdvec(source_data);

        sham::DeviceBuffer<T> dest_buffer(2, dev_sched);
        REQUIRE_EXCEPTION_THROW(source_buffer.copy_range(0, 5, dest_buffer), std::invalid_argument);
    }
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:move", 1) {
    using namespace sham;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    std::vector<int> data_a = {1, 2, 3};
    std::vector<int> data_b = {4, 5, 6, 7, 8};

    DeviceBuffer<int> a(data_a.size(), dev_sched);
    DeviceBuffer<int> b(data_b.size(), dev_sched);
    a.copy_from_stdvec(data_a);
    b.copy_from_stdvec(data_b);

    // the memory, its events and the size must be exchanged together
    std::swap(a, b);
    REQUIRE_EQUAL(a.copy_to_stdvec(), data_b);
    REQUIRE_EQUAL(b.copy_to_stdvec(), data_a);

    a = std::move(b);
    REQUIRE_EQUAL(a.copy_to_stdvec(), data_a);
    REQUIRE_EQUAL(b.copy_to_stdvec(), data_b);

    DeviceBuffer<int> c(std::move(a));
    REQUIRE_EQUAL(c.copy_to_stdvec(), data_a);
}

NEW_TEST(Unittest, "shambackends/details/memoryHandle:TrackedUSMPtr", 1) {
    using namespace sham;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    static_assert(!std::is_copy_constructible_v<details::TrackedUSMPtr<device>>);
    static_assert(!std::is_copy_assignable_v<details::TrackedUSMPtr<device>>);

    auto tracked_ptr = details::acquire_usm_ptr<device>(1024, dev_sched);
    void *ptr        = tracked_ptr.get_hold().get_raw_ptr();
    REQUIRE(tracked_ptr.is_valid());
    REQUIRE(tracked_ptr.get_events().is_empty());
    REQUIRE(ptr != nullptr);

    details::TrackedUSMPtr<device> moved = std::move(tracked_ptr);
    REQUIRE(!tracked_ptr.is_valid());
    REQUIRE(moved.is_valid());
    REQUIRE(moved.get_hold().get_raw_ptr() == ptr);

    // take the memory out of the tracked pointer, then rebuild a tracked pointer from it
    USMPtrHolder<device> holder = moved.extract_holder();
    REQUIRE(!moved.is_valid());
    REQUIRE(holder.get_raw_ptr() == ptr);

    details::TrackedUSMPtr<device> rebuilt(std::move(holder));
    REQUIRE(rebuilt.is_valid());
    REQUIRE(rebuilt.get_hold().get_raw_ptr() == ptr);

    details::release_usm_ptr(std::move(rebuilt));
    REQUIRE(!rebuilt.is_valid());

    // empty allocations are valid tracked pointers
    auto empty = details::acquire_usm_ptr<device>(0, dev_sched);
    REQUIRE(empty.is_valid());
    REQUIRE(empty.get_hold().get_raw_ptr() == nullptr);
}

namespace {

    /// Submit a slow kernel writing base + i, and return its event without waiting.
    /// Checking that this event is complete tells if the kernel was waited for.
    sycl::event submit_slow_fill(
        sham::DeviceQueue &q, sham::EventList &depends_list, int *ptr, size_t size, int base) {
        return q.submit(depends_list, [&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>(size), [=](sycl::item<1> item) {
                int i = static_cast<int>(item.get_linear_id());

                // xorshift, never 0 but the compiler does not know it
                u32 x = static_cast<u32>(i) + 1;
                for (u32 k = 0; k < 50000; k++) {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                }

                ptr[i] = (x == 0) ? -1 : base + i;
            });
        });
    }

    /// Call submit_slow_fill on a whole buffer
    template<sham::USMKindTarget target>
    sycl::event slow_fill(sham::DeviceBuffer<int, target> &buf, int base) {
        sham::EventList depends_list;
        int *ptr      = buf.get_write_access(depends_list);
        sycl::event e = submit_slow_fill(buf.get_queue(), depends_list, ptr, buf.get_size(), base);
        buf.complete_event_state(e);
        return e;
    }

    /// Call submit_slow_fill on a tracked pointer
    template<sham::USMKindTarget target>
    sycl::event slow_fill(
        sham::details::TrackedUSMPtr<target> &tracked_ptr, size_t size, int base) {
        sham::EventList depends_list;
        tracked_ptr.get_events().write_access(depends_list);
        int *ptr      = tracked_ptr.get_hold().template ptr_cast<int>();
        sycl::event e = submit_slow_fill(
            tracked_ptr.get_hold().get_dev_scheduler().get_queue(), depends_list, ptr, size, base);
        tracked_ptr.get_events().complete_state(e);
        return e;
    }

    /// Data written by slow_fill
    std::vector<int> slow_fill_result(size_t size, int base) {
        std::vector<int> ret(size);
        std::iota(ret.begin(), ret.end(), base);
        return ret;
    }

    bool is_complete(const sycl::event &e) {
        return e.get_info<sycl::info::event::command_execution_status>()
               == sycl::info::event_command_status::complete;
    }

    /// Bytes currently allocated for a given target
    template<sham::USMKindTarget target>
    size_t get_allocated_bytes() {
        sham::MemPerfInfos infos = sham::details::get_mem_perf_info();
        if constexpr (target == sham::device) {
            return infos.allocated_byte_device;
        } else if constexpr (target == sham::shared) {
            return infos.allocated_byte_shared;
        } else {
            return infos.allocated_byte_host;
        }
    }

    /// Run a test on every USM target supported by the device, and check that it does not leak
    template<class Func>
    void for_each_usm_target(Func &&func) {
        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        auto run = [&]<sham::USMKindTarget target>() {
            size_t allocated_before = get_allocated_bytes<target>();
            func.template operator()<target>(dev_sched);
            REQUIRE_EQUAL(get_allocated_bytes<target>(), allocated_before);
        };

        run.template operator()<sham::device>();
        run.template operator()<sham::host>();
        if (dev_sched->get_queue().q.get_device().has(sycl::aspect::usm_shared_allocations)) {
            run.template operator()<sham::shared>();
        }
    }

} // namespace

NEW_TEST(Unittest, "shambackends/DeviceBuffer:destructor(pending work)", 1) {
    for_each_usm_target([]<sham::USMKindTarget target>(const sham::DeviceScheduler_ptr &sched) {
        sycl::event e;
        {
            sham::DeviceBuffer<int, target> buf(1000, sched);
            e = slow_fill(buf, 10);
        }
        REQUIRE(is_complete(e));
    });
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:resize(pending work)", 1) {
    for_each_usm_target([]<sham::USMKindTarget target>(const sham::DeviceScheduler_ptr &sched) {
        // all of those sizes trigger a reallocation, so the old memory is freed
        for (size_t new_size : {3000, 100, 0}) {
            for (bool keep_data : {true, false}) {
                sham::DeviceBuffer<int, target> buf(1000, sched);
                sycl::event e = slow_fill(buf, 10);

                buf.resize(new_size, keep_data);

                REQUIRE(is_complete(e));
                REQUIRE_EQUAL(buf.get_size(), new_size);
                REQUIRE(buf.get_mem_usage() >= new_size * sizeof(int));

                if (keep_data) {
                    size_t kept              = std::min<size_t>(new_size, 1000);
                    std::vector<int> content = buf.copy_to_stdvec();
                    content.resize(kept);
                    REQUIRE_EQUAL(content, slow_fill_result(kept, 10));
                }
            }
        }
    });
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:move(pending work)", 1) {
    for_each_usm_target([]<sham::USMKindTarget target>(const sham::DeviceScheduler_ptr &sched) {
        sham::DeviceBuffer<int, target> a(1000, sched);
        size_t mem_a  = a.get_mem_usage();
        sycl::event e = slow_fill(a, 10);

        {
            sham::DeviceBuffer<int, target> b(300, sched);
            size_t mem_b = b.get_mem_usage();
            slow_fill(b, 20);
            REQUIRE(mem_a != mem_b);

            // the size of the allocation must follow the memory
            std::swap(a, b);
            REQUIRE_EQUAL(a.get_mem_usage(), mem_b);
            REQUIRE_EQUAL(b.get_mem_usage(), mem_a);

            std::swap(a, b);
            REQUIRE_EQUAL(a.get_mem_usage(), mem_a);
            REQUIRE_EQUAL(b.get_mem_usage(), mem_b);

            // b now owns the memory of a, and the work pending on it
            a = std::move(b);
            REQUIRE_EQUAL(a.get_size(), 300);
            REQUIRE_EQUAL(a.get_mem_usage(), mem_b);
            REQUIRE_EQUAL(b.get_size(), 1000);
            REQUIRE_EQUAL(b.get_mem_usage(), mem_a);
        }

        REQUIRE(is_complete(e));
        REQUIRE_EQUAL(a.copy_to_stdvec(), slow_fill_result(300, 20));
    });
}

NEW_TEST(Unittest, "shambackends/DeviceBuffer:use after move", 1) {
    for_each_usm_target([]<sham::USMKindTarget target>(const sham::DeviceScheduler_ptr &sched) {
        sham::DeviceBuffer<int, target> buf(10, sched);
        sham::DeviceBuffer<int, target> moved(std::move(buf));

        sham::EventList depends_list;
        REQUIRE_EXCEPTION_THROW((void) buf.get_read_access(depends_list), std::runtime_error);
        REQUIRE_EXCEPTION_THROW((void) buf.get_write_access(depends_list), std::runtime_error);
        REQUIRE_EXCEPTION_THROW(buf.synchronize(), std::runtime_error);

        // it can still be assigned
        slow_fill(moved, 10);
        buf = std::move(moved);
        REQUIRE_EQUAL(buf.copy_to_stdvec(), slow_fill_result(10, 10));
    });
}

NEW_TEST(Unittest, "shambackends/details/memoryHandle:TrackedUSMPtr(pending work)", 1) {
    for_each_usm_target([]<sham::USMKindTarget target>(const sham::DeviceScheduler_ptr &sched) {
        constexpr size_t size  = 1000;
        constexpr size_t bytes = size * sizeof(int);

        // destructor
        sycl::event e;
        {
            auto tracked_ptr = sham::details::acquire_usm_ptr<target>(bytes, sched);
            e                = slow_fill(tracked_ptr, size, 10);
        }
        REQUIRE(is_complete(e));

        // release
        auto released = sham::details::acquire_usm_ptr<target>(bytes, sched);
        e             = slow_fill(released, size, 10);
        sham::details::release_usm_ptr(std::move(released));
        REQUIRE(is_complete(e));
        REQUIRE(!released.is_valid());

        // move assignment, the size of the allocation must follow the memory
        auto a    = sham::details::acquire_usm_ptr<target>(bytes, sched);
        void *ptr = a.get_hold().get_raw_ptr();
        e         = slow_fill(a, size, 10);
        {
            auto b = sham::details::acquire_usm_ptr<target>(2 * bytes, sched);
            a      = std::move(b);
            REQUIRE(b.get_hold().get_raw_ptr() == ptr);
            REQUIRE_EQUAL(a.get_hold().get_bytesize(), 2 * bytes);
            REQUIRE_EQUAL(b.get_hold().get_bytesize(), bytes);
        }
        REQUIRE(is_complete(e));

        // extract_holder
        e                                 = slow_fill(a, size, 10);
        sham::USMPtrHolder<target> holder = a.extract_holder();
        REQUIRE(is_complete(e));
        REQUIRE_EQUAL(holder.get_bytesize(), 2 * bytes);

        // use after move
        REQUIRE(!a.is_valid());
        REQUIRE_EXCEPTION_THROW((void) a.get_events(), std::runtime_error);
        REQUIRE_EXCEPTION_THROW((void) a.extract_holder(), std::runtime_error);
    });
}
