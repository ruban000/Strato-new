// SPDX-License-Identifier: MPL-2.0
// Copyright © 2020 Skyline Team and Contributors (https://github.com/skyline-emu/)

#include <gpu.h>
#include <chrono>
#include <common/signal.h>
#include <common/settings.h>
#include <loader/loader.h>
#include <kernel/types/KProcess.h>
#include <soc.h>
#include <os.h>
#include "channel.h"
#include "macro/macro_state.h"

namespace skyline::soc::gm20b {
    /**
     * @brief A single pushbuffer method header that describes a compressed method sequence
     * @url https://github.com/NVIDIA/open-gpu-doc/blob/ab27fc22db5de0d02a4cabe08e555663b62db4d4/manuals/volta/gv100/dev_ram.ref.txt#L850
     * @url https://github.com/NVIDIA/open-gpu-doc/blob/ab27fc22db5de0d02a4cabe08e555663b62db4d4/classes/host/clb06f.h#L179
     */
    union PushBufferMethodHeader {
        u32 raw;

        enum class TertOp : u8 {
            Grp0IncMethod = 0,
            Grp0SetSubDevMask = 1,
            Grp0StoreSubDevMask = 2,
            Grp0UseSubDevMask = 3,
            Grp2NonIncMethod = 0,
        };

        enum class SecOp : u8 {
            Grp0UseTert = 0,
            IncMethod = 1,
            Grp2UseTert = 2,
            NonIncMethod = 3,
            ImmdDataMethod = 4,
            OneInc = 5,
            Reserved6 = 6,
            EndPbSegment = 7,
        };

        u16 methodAddress : 12;
        struct {
            u8 _pad0_ : 4;
            u16 subDeviceMask : 12;
        };

        struct {
            u16 _pad1_ : 13;
            SubchannelId methodSubChannel : 3;
            union {
                TertOp tertOp : 3;
                u16 methodCount : 13;
                u16 immdData : 13;
            };
        };

        struct {
            u32 _pad2_ : 29;
            SecOp secOp : 3;
        };

        /**
         * @brief Checks if a method is 'pure' i.e. does not touch macro or GPFIFO methods
         */
        bool Pure() const {
            u32 size{[&]() -> u32  {
                switch (secOp) {
                    case SecOp::NonIncMethod:
                    case SecOp::ImmdDataMethod:
                        return 0;
                    case SecOp::OneInc:
                        return 1;
                    default:
                        return methodCount;
                }
            }()};

            u32 end{static_cast<u32>(methodAddress + size)};
            return end < engine::EngineMethodsEnd && methodAddress >= engine::GPFIFO::RegisterCount;
        }
    };
    static_assert(sizeof(PushBufferMethodHeader) == sizeof(u32));

    static u64 DiagnosticNowNs() {
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    ChannelGpfifo::ChannelGpfifo(const DeviceState &state, ChannelContext &channelCtx, size_t numEntries) :
        state(state),
        gpfifoEngine(state.soc->host1x.syncpoints, channelCtx),
        channelCtx(channelCtx),
        gpEntries(numEntries),
        diagnosticsEnabled{*state.settings->gpuStallDiagnostics},
        thread(std::thread(&ChannelGpfifo::Run, this)) {
        if (diagnosticsEnabled) {
            diagnosticLastProgressNs.store(DiagnosticNowNs(), std::memory_order_relaxed);
            diagnosticThread = std::thread(&ChannelGpfifo::DiagnosticRun, this);
            LOGI("GPU stall diagnostics enabled: watchdog reports GPFIFO progress every 1 second");
        }
    }

    void ChannelGpfifo::SendFull(u32 method, GpfifoArgument argument, SubchannelId subChannel, bool lastCall) {
        const u32 argumentValue{*argument};
        if (diagnosticsEnabled) {
            diagnosticLastMethod.store(method, std::memory_order_relaxed);
            diagnosticLastSubchannel.store(static_cast<u8>(subChannel), std::memory_order_relaxed);
        }

        try {
            if (method < engine::GPFIFO::RegisterCount) {
                gpfifoEngine.CallMethod(method, argumentValue);
            } else if (method < engine::EngineMethodsEnd) { [[likely]]
                SendPure(method, argumentValue, subChannel);
            } else {
                switch (subChannel) {
                    case SubchannelId::ThreeD:
                        skipDirtyFlushes = channelCtx.maxwell3D.HandleMacroCall(method - engine::EngineMethodsEnd, argument, lastCall,
                                                                                [&executor = channelCtx.executor, this] {
                                                                                    if (diagnosticsEnabled)
                                                                                        diagnosticStage.store(DiagnosticStage::WaitingForGpu, std::memory_order_relaxed);
                                                                                    executor.Submit({}, true);
                                                                                    if (diagnosticsEnabled)
                                                                                        diagnosticStage.store(DiagnosticStage::ProcessingEntry, std::memory_order_relaxed);
                                                                                });
                        break;
                    case SubchannelId::TwoD:
                        skipDirtyFlushes = channelCtx.fermi2D.HandleMacroCall(method - engine::EngineMethodsEnd, argument, lastCall,
                                                                              [&executor = channelCtx.executor, this] {
                                                                                  if (diagnosticsEnabled)
                                                                                      diagnosticStage.store(DiagnosticStage::WaitingForGpu, std::memory_order_relaxed);
                                                                                  executor.Submit({}, true);
                                                                                  if (diagnosticsEnabled)
                                                                                      diagnosticStage.store(DiagnosticStage::ProcessingEntry, std::memory_order_relaxed);
                                                                              });
                        break;
                    default:
                        LOGW("Called method 0x{:X} out of bounds for engine 0x{:X}, args: 0x{:X}", method, subChannel, argumentValue);
                        break;
                }
            }
        } catch (...) {
            LOGE("GPFIFO dispatch failed: method=0x{:X}, subchannel={}, argument=0x{:08X}, lastCall={}",
                 method, static_cast<u8>(subChannel), argumentValue, lastCall);
            if (diagnosticsEnabled)
                diagnosticStage.store(DiagnosticStage::Failed, std::memory_order_relaxed);
            throw;
        }
    }

    void ChannelGpfifo::SendPure(u32 method, u32 argument, SubchannelId subChannel) {
        if (diagnosticsEnabled) {
            diagnosticLastMethod.store(method, std::memory_order_relaxed);
            diagnosticLastSubchannel.store(static_cast<u8>(subChannel), std::memory_order_relaxed);
        }
        if (subChannel == SubchannelId::ThreeD) [[likely]] {
            channelCtx.maxwell3D.CallMethod(method, argument);
            return;
        }

        switch (subChannel) {
            case SubchannelId::ThreeD:
                channelCtx.maxwell3D.CallMethod(method, argument);
                break;
            case SubchannelId::Compute:
                channelCtx.keplerCompute.CallMethod(method, argument);
                break;
            case SubchannelId::Inline2Mem:
                channelCtx.inline2Memory.CallMethod(method, argument);
                break;
            case SubchannelId::Copy:
                channelCtx.maxwellDma.CallMethod(method, argument);
                break;
            case SubchannelId::TwoD:
                channelCtx.fermi2D.CallMethod(method, argument);
                break;
            default:
                LOGW("Called method 0x{:X} in unimplemented engine 0x{:X}, args: 0x{:X}", method, subChannel, argument);
                break;
        }
    }

    void ChannelGpfifo::SendPureBatchNonInc(u32 method, span<u32> arguments, SubchannelId subChannel) {
        if (diagnosticsEnabled) {
            diagnosticLastMethod.store(method, std::memory_order_relaxed);
            diagnosticLastSubchannel.store(static_cast<u8>(subChannel), std::memory_order_relaxed);
        }
        switch (subChannel) {
            case SubchannelId::ThreeD:
                channelCtx.maxwell3D.CallMethodBatchNonInc(method, arguments);
                break;
            case SubchannelId::Compute:
                channelCtx.keplerCompute.CallMethodBatchNonInc(method, arguments);
                break;
            case SubchannelId::Inline2Mem:
                channelCtx.inline2Memory.CallMethodBatchNonInc(method, arguments);
                break;
            case SubchannelId::Copy:
                channelCtx.maxwellDma.CallMethodBatchNonInc(method, arguments);
                break;
            default:
                LOGW("Called method 0x{:X} in unimplemented engine 0x{:X} with batch args", method, subChannel);
                break;
        }
    }

    void ChannelGpfifo::Process(GpEntry gpEntry) {
        if (!gpEntry.size) {
            // This is a GPFIFO control entry, all control entries have a zero length and contain no pushbuffers
            switch (gpEntry.opcode) {
                case GpEntry::Opcode::Nop:
                    return;
                default:
                    LOGW("Unsupported GpEntry control opcode used: {}", static_cast<u8>(gpEntry.opcode));
                    return;
            }
        }

        auto pushBufferMappedRanges{channelCtx.asCtx->gmmu.TranslateRange(gpEntry.Address(), gpEntry.size * sizeof(u32))};

        bool pushBufferCopied{}; //!< Set by the below lambda in order to track if the pushbuffer is a copy of guest memory or not
        auto pushBuffer{[&]() -> span<u32> {
            if (pushBufferMappedRanges.size() == 1) {
                return pushBufferMappedRanges.front().cast<u32>();
            } else {
                // Create an intermediate copy of pushbuffer data if it's split across multiple mappings
                pushBufferData.resize(gpEntry.size);
                channelCtx.asCtx->gmmu.Read<u32>(pushBufferData, gpEntry.Address());
                pushBufferCopied = true;
                return span(pushBufferData);
            }
        }()};

        bool pushbufferDirty{false};

        for (auto range : pushBufferMappedRanges) {
            if (channelCtx.executor.usageTracker.dirtyIntervals.Intersect(range)) {
                if (skipDirtyFlushes)
                    pushbufferDirty = true;
                else
                    channelCtx.executor.Submit({}, true);
            }
        }

        // There will be at least one entry here
        auto entry{pushBuffer.begin()};

        auto getArgument{[&](){
            return GpfifoArgument{pushBufferCopied ? *entry : 0, pushBufferCopied ? nullptr : entry.base(), pushbufferDirty};
        }};

        // Executes the current split method, returning once execution is finished or the current GpEntry has reached its end
        auto resumeSplitMethod{[&](){
            switch (resumeState.state) {
                case MethodResumeState::State::Inc:
                    while (entry != pushBuffer.end() && resumeState.remaining) {
                        SendFull(resumeState.address++, getArgument(), resumeState.subChannel, --resumeState.remaining == 0);
                        entry++;
                    }

                    break;
                case MethodResumeState::State::OneInc:
                    SendFull(resumeState.address++, getArgument(), resumeState.subChannel, --resumeState.remaining == 0);
                    entry++;

                    // After the first increment OneInc methods work the same as a NonInc method, this is needed so they can resume correctly if they are broken up by multiple GpEntries
                    resumeState.state = MethodResumeState::State::NonInc;
                    [[fallthrough]];
                case MethodResumeState::State::NonInc:
                    while (entry != pushBuffer.end() && resumeState.remaining) {
                        SendFull(resumeState.address, getArgument(), resumeState.subChannel, --resumeState.remaining == 0);
                        entry++;
                    }

                    break;
            }
        }};

        // We've a method from a previous GpEntry that needs resuming
        if (resumeState.remaining)
            resumeSplitMethod();

        // Process more methods if the entries are still not all used up after handling resuming
        for (; entry != pushBuffer.end(); entry++) {
            if (entry >= pushBuffer.end()) [[unlikely]]
                throw exception("GPFIFO buffer overflow!"); // This should never happen

            // Entries containing all zeroes is a NOP, skip over them
            for (; *entry == 0; entry++)
                if (entry == std::prev(pushBuffer.end()))
                    return;

            PushBufferMethodHeader methodHeader{.raw = *entry};

            // Needed in order to check for methods split across multiple GpEntries
            ssize_t remainingEntries{std::distance(entry, pushBuffer.end()) - 1};

            // Handles storing state and initial execution for methods that are split across multiple GpEntries
            auto startSplitMethod{[&](auto methodState) {
                resumeState = {
                    .remaining = methodHeader.methodCount,
                    .address = methodHeader.methodAddress,
                    .subChannel = methodHeader.methodSubChannel,
                    .state = methodState
                };

                // Skip over method header as `resumeSplitMethod` doesn't expect it to be there
                entry++;

                resumeSplitMethod();
            }};

            /**
             * @brief Handles execution of a specific method type as specified by the State template parameter
             */
            auto dispatchCalls{[&]<MethodResumeState::State State> () {
                /**
                 * @brief Gets the offset to apply to the method address for a given dispatch loop index
                 */
                auto methodOffset{[] (u32 i) -> u32 {
                    if constexpr(State == MethodResumeState::State::Inc)
                        return i;
                    else if constexpr (State == MethodResumeState::State::OneInc)
                        return i ? 1 : 0;
                    else
                        return 0;
                }};

                constexpr u32 BatchCutoff{4}; //!< Cutoff needed to send method calls in a batch which is espcially important for UBO updates. This helps to avoid the extra overhead batching for small packets.
                // TODO: Only batch for specific target methods like UBO updates, since normal dispatch is generally cheaper

                if (remainingEntries >= methodHeader.methodCount) { [[likely]]
                    if (methodHeader.Pure()) [[likely]] {
                        if constexpr (State == MethodResumeState::State::NonInc) {
                            // For pure noninc methods we can send all method calls as a span in one go
                            if (methodHeader.methodCount > BatchCutoff) [[unlikely]] {
                                SendPureBatchNonInc(methodHeader.methodAddress, span(&(*++entry), methodHeader.methodCount), methodHeader.methodSubChannel);

                                entry += methodHeader.methodCount - 1;
                                return false;
                            }
                        } else if constexpr (State == MethodResumeState::State::OneInc) {
                            // For pure oneinc methods we can send the initial method then send the rest as a span in one go
                            if (methodHeader.methodCount > (BatchCutoff + 1)) [[unlikely]] {
                                SendPure(methodHeader.methodAddress, *++entry, methodHeader.methodSubChannel);
                                SendPureBatchNonInc(methodHeader.methodAddress + 1, span((++entry).base(), methodHeader.methodCount - 1), methodHeader.methodSubChannel);

                                entry += methodHeader.methodCount - 2;
                                return false;
                            }
                        }

                        #pragma unroll(2)
                        for (u32 i{}; i < methodHeader.methodCount; i++)
                            SendPure(methodHeader.methodAddress + methodOffset(i), *++entry, methodHeader.methodSubChannel);
                    } else {
                        // Slow path for methods that touch GPFIFO or macros
                        for (u32 i{}; i < methodHeader.methodCount; i++) {
                            entry++;
                            SendFull(methodHeader.methodAddress + methodOffset(i), getArgument(), methodHeader.methodSubChannel, i == methodHeader.methodCount - 1);
                        }
                    }
                } else {
                    startSplitMethod(State);
                    return true;
                }

                return false;
            }};

            /**
             * @brief Handles execution of a single method
             * @return If the this was the final method in the current GpEntry
             */
            auto processMethod{[&] () -> bool {
                if (methodHeader.secOp == PushBufferMethodHeader::SecOp::IncMethod)  [[likely]] {
                    return dispatchCalls.operator()<MethodResumeState::State::Inc>();
                } else if (methodHeader.secOp == PushBufferMethodHeader::SecOp::OneInc) [[likely]] {
                    return dispatchCalls.operator()<MethodResumeState::State::OneInc>();
                } else if (methodHeader.secOp == PushBufferMethodHeader::SecOp::ImmdDataMethod) {
                    if (methodHeader.Pure())
                        SendPure(methodHeader.methodAddress, methodHeader.immdData, methodHeader.methodSubChannel);
                    else
                        SendFull(methodHeader.methodAddress, GpfifoArgument{methodHeader.immdData}, methodHeader.methodSubChannel, true);

                    return false;
                } else if (methodHeader.secOp == PushBufferMethodHeader::SecOp::NonIncMethod) [[unlikely]] {
                    return dispatchCalls.operator()<MethodResumeState::State::NonInc>();
                } else if (methodHeader.secOp == PushBufferMethodHeader::SecOp::EndPbSegment) [[unlikely]] {
                    return true;
                } else if (methodHeader.secOp == PushBufferMethodHeader::SecOp::Grp0UseTert) {
                    if (methodHeader.tertOp == PushBufferMethodHeader::TertOp::Grp0SetSubDevMask)
                        return false;

                    throw exception("Unsupported pushbuffer method TertOp: {}", static_cast<u8>(methodHeader.tertOp));
                } else {
                    throw exception("Unsupported pushbuffer method SecOp: {}", static_cast<u8>(methodHeader.secOp));
                }
            }};

            bool hitEnd{[&]() {
                if (methodHeader.methodSubChannel != SubchannelId::ThreeD) [[unlikely]]
                    channelCtx.maxwell3D.FlushEngineState(); // Flush the 3D engine state when doing any calls to other engines
                return processMethod();
            }()};

            if (hitEnd)
                break;
        }
    }

    void ChannelGpfifo::DiagnosticRun() {
        if (int result{pthread_setname_np(pthread_self(), "GPFifoWatch")})
            LOGW("Failed to set GPU diagnostics thread name: {}", strerror(result));
        AsyncLogger::UpdateTag();

        std::unique_lock lock{diagnosticMutex};
        while (!diagnosticCondition.wait_for(lock, std::chrono::seconds(1), [this] {
            return diagnosticStop.load(std::memory_order_acquire);
        })) {
            lock.unlock();

            const u64 now{DiagnosticNowNs()};
            const u64 submitted{diagnosticSubmittedEntries.load(std::memory_order_relaxed)};
            const u64 processed{diagnosticProcessedEntries.load(std::memory_order_relaxed)};
            const u64 lastPush{diagnosticLastPushNs.load(std::memory_order_relaxed)};
            const u64 lastProgress{diagnosticLastProgressNs.load(std::memory_order_relaxed)};
            const auto stage{diagnosticStage.load(std::memory_order_relaxed)};
            const char *stageName{"waiting-for-entries"};
            switch (stage) {
                case DiagnosticStage::WaitingForEntries: stageName = "waiting-for-entries"; break;
                case DiagnosticStage::ProcessingEntry: stageName = "processing-entry"; break;
                case DiagnosticStage::WaitingForGpu: stageName = "waiting-for-gpu-completion"; break;
                case DiagnosticStage::SubmittingBatch: stageName = "submitting-gpu-batch"; break;
                case DiagnosticStage::Failed: stageName = "failed"; break;
            }

            const auto lastPushAge{lastPush ? fmt::format("{} ms", (now - lastPush) / 1'000'000) : std::string{"never"}};
            const u64 progressAgeMs{lastProgress ? (now - lastProgress) / 1'000'000 : 0};
            const u64 pending{submitted > processed ? submitted - processed : 0};
            LOGI("GPU STALL WATCHDOG: stage={}, GPFIFO entries submitted={}, processed={}, pending={}, GPU batches submitted={}, active entry=0x{:X} ({} words), last method=0x{:X}, subchannel={}, last push={} ago, last progress={} ms ago",
                 stageName, submitted, processed, pending,
                 diagnosticSubmittedBatches.load(std::memory_order_relaxed),
                 diagnosticCurrentAddress.load(std::memory_order_relaxed),
                 diagnosticCurrentSize.load(std::memory_order_relaxed),
                 diagnosticLastMethod.load(std::memory_order_relaxed),
                 diagnosticLastSubchannel.load(std::memory_order_relaxed),
                 lastPushAge, progressAgeMs);

            // Once the FIFO has gone idle, capture guest-thread wait state to identify
            // whether the game is blocked on a kernel synchronization primitive.
            if (pending == 0 && lastPush && now - lastPush >= 3'000'000'000ULL)
                state.process->LogThreadDiagnostics();

            lock.lock();
        }
    }
    void ChannelGpfifo::Run() {
        if (int result{pthread_setname_np(pthread_self(), "GPFIFO")})
            LOGW("Failed to set the thread name: {}", strerror(result));
        AsyncLogger::UpdateTag();

        try {
            bool channelLocked{};

            gpEntries.Process([this, &channelLocked](GpEntry gpEntry) {
                LOGD("Processing pushbuffer: 0x{:X}, Size: 0x{:X}", gpEntry.Address(), +gpEntry.size);
                if (diagnosticsEnabled) {
                    diagnosticStage.store(DiagnosticStage::ProcessingEntry, std::memory_order_relaxed);
                    diagnosticCurrentAddress.store(gpEntry.Address(), std::memory_order_relaxed);
                    diagnosticCurrentSize.store(gpEntry.size, std::memory_order_relaxed);
                }

                if (!channelLocked) {
                    channelCtx.Lock();
                    channelLocked = true;
                }

                Process(gpEntry);
                if (diagnosticsEnabled) {
                    diagnosticProcessedEntries.fetch_add(1, std::memory_order_relaxed);
                    diagnosticLastProgressNs.store(DiagnosticNowNs(), std::memory_order_relaxed);
                    diagnosticCurrentAddress.store(0, std::memory_order_relaxed);
                    diagnosticCurrentSize.store(0, std::memory_order_relaxed);
                }
            }, [this, &channelLocked]() {
                // If we run out of GpEntries to process ensure we submit any remaining GPU work before waiting for more to arrive
                LOGD("Finished processing pushbuffer batch");
                if (diagnosticsEnabled)
                    diagnosticStage.store(DiagnosticStage::SubmittingBatch, std::memory_order_relaxed);
                if (channelLocked) {
                    channelCtx.executor.Submit();
                    channelCtx.Unlock();
                    channelLocked = false;
                    if (diagnosticsEnabled) {
                        diagnosticSubmittedBatches.fetch_add(1, std::memory_order_relaxed);
                        diagnosticLastProgressNs.store(DiagnosticNowNs(), std::memory_order_relaxed);
                    }
                }
                if (diagnosticsEnabled)
                    diagnosticStage.store(DiagnosticStage::WaitingForEntries, std::memory_order_relaxed);
            });
        } catch (const signal::SignalException &e) {
            if (diagnosticsEnabled)
                diagnosticStage.store(DiagnosticStage::Failed, std::memory_order_relaxed);
            if (e.signal != SIGINT) {
                LOGE("{}\nStack Trace:{}", e.what(), state.loader->GetStackTrace(e.frames));
                signal::BlockSignal({SIGINT});
                state.process->Kill(false);
            }
        } catch (const exception &e) {
            if (diagnosticsEnabled)
                diagnosticStage.store(DiagnosticStage::Failed, std::memory_order_relaxed);
            LOGENF("{}\nStack Trace:{}", e.what(), state.loader->GetStackTrace(e.frames));
            signal::BlockSignal({SIGINT});
            state.process->Kill(false);
        } catch (const std::exception &e) {
            if (diagnosticsEnabled)
                diagnosticStage.store(DiagnosticStage::Failed, std::memory_order_relaxed);
            LOGE("{}", e.what());
            signal::BlockSignal({SIGINT});
            state.process->Kill(false);
        }
    }

    void ChannelGpfifo::Push(span<GpEntry> entries) {
        if (diagnosticsEnabled) {
            diagnosticSubmittedEntries.fetch_add(entries.size(), std::memory_order_relaxed);
            diagnosticLastPushNs.store(DiagnosticNowNs(), std::memory_order_relaxed);
        }
        gpEntries.Append(entries);
    }

    void ChannelGpfifo::Push(GpEntry entry) {
        if (diagnosticsEnabled) {
            diagnosticSubmittedEntries.fetch_add(1, std::memory_order_relaxed);
            diagnosticLastPushNs.store(DiagnosticNowNs(), std::memory_order_relaxed);
        }
        gpEntries.Push(entry);
    }

    ChannelGpfifo::~ChannelGpfifo() {
        if (diagnosticThread.joinable()) {
            diagnosticStop.store(true, std::memory_order_release);
            diagnosticCondition.notify_all();
            diagnosticThread.join();
        }
        if (thread.joinable()) {
            pthread_kill(thread.native_handle(), SIGINT);
            thread.join();
        }
    }
}
