#ifndef TRITON_THIRD_PARTY_AMD_INCLUDE_DIALECT_TRITONAMDGPU_IR_TARGETFEATURES_H_
#define TRITON_THIRD_PARTY_AMD_INCLUDE_DIALECT_TRITONAMDGPU_IR_TARGETFEATURES_H_

#include "mlir/Dialect/LLVMIR/ROCDLTargetInfo.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include <optional>
#include <string>

namespace mlir::triton {
enum class RMWOp : uint32_t;
} // namespace mlir::triton

namespace mlir::triton::amdgpu {

// WMMA table tags: LLVM's feature names, plus one for the gfx1250-strict
// restrictions LLVM does not describe.
inline constexpr llvm::StringLiteral kWmmaF4InstsFeature = "wmma-f4-insts";
inline constexpr llvm::StringLiteral kWmma16x16x128Fp8InstsFeature =
    "wmma-16x16x128fp8-insts";
inline constexpr llvm::StringLiteral kWmmaRestrictedInstsFeature =
    "wmma-restricted-insts";

// For tuning heuristics only; query capabilities with has() or supports*().
enum class ISAFamily {
  Unknown,
  CDNA2,
  CDNA3,
  CDNA4,
  CDNA5,
  RDNA3,
  RDNA4m,
  RDNA4,
};

// Parsed by ROCDL::TargetInfo, so processors, target IDs and triples all work.
// An empty or unknown arch yields a target with no features.
class TargetFeatures {
public:
  struct LDSTransLoadParams {
    // Number of bits that each lane reads per issued instruction.
    unsigned instBitWidth;
    // Number of elements that the instruction needs to be contiguous in LDS.
    unsigned tileSize;
    // Number of leading bases in the order-preserving interleaving of register
    // and lane bases in the address layout of the full instruction tile. I.e.,
    // addr basis order:
    //   leading reg bases
    //   leading lane bases
    //   remaining reg bases
    //   remaining lane bases
    unsigned leadingRegBases;
    unsigned leadingLaneBases;
  };

  explicit TargetFeatures(std::optional<StringRef> arch);
  explicit TargetFeatures(StringRef arch);

  static TargetFeatures fromModuleOp(ModuleOp moduleOp);
  static std::optional<TargetFeatures> tryFromModuleOp(ModuleOp moduleOp);

  StringRef getArch() const;

  ISAFamily getISAFamily() const;

  const ::mlir::ROCDL::TargetInfo &getTargetInfo() const { return info; }
  llvm::AMDGPU::GPUKind getGPUKind() const { return info.getGPUKind(); }
  bool has(llvm::AMDGPU::AMDGPUFeature feature) const {
    return info.has(feature);
  }

  bool isCDNA() const;
  bool isRDNA() const;
  bool isCDNA3() const;
  bool isCDNA4() const;
  bool isCDNA5() const;
  bool isGFX1250Strict() const;

  int getWarpSize() const;
  bool supportsWaveId() const;
  int getSharedMemorySize() const;
  int getSharedMemoryBanks() const;
  size_t getSharedMemoryPartitionSize() const;

  std::optional<LDSTransLoadParams> queryLDSTransLoadParams(int bitWidth) const;

  bool supportsDirectToLdsScatter() const;
  bool supportsDirectToLdsLoadBitWidth(int bitWidth) const;
  bool supportsDirectFromLdsStoreBitWidth(int bitWidth) const;
  bool supportsBufferLoadToLocal() const;

  bool requiresAliasInfoForAsyncOps() const;
  bool useAsyncMarks() const;

  bool supportsTDM() const;
  bool supportsMultiCTALaunch() const;
  bool supportsMulticast() const;
  unsigned getMaxMulticastMaskPopcount() const;
  bool supportsClusterLoadBitWidth(int bitWidth) const;

  bool supportsBufferAtomicRMW() const;
  bool supportsBufferAtomicRMWOp(RMWOp op) const;
  bool supportsBufferAtomicFadd(Type elementType) const;
  bool supportsBufferAtomicFMinMax(Type elementType) const;
  int32_t getBufferAtomicCachePolicy(bool hasUsers) const;

  bool supportMaximumMinimum() const;
  bool supportDppBroadcast() const;
  bool supportsPermlane16Swap() const;
  bool supportsPermlane32Swap() const;
  bool supportsCvtPkScalePk2() const;
  bool supportsCvtPkScalePk8() const;
  bool supportsCvtPkScalePk8Upcast() const;
  bool supportsCvtPkScalePk8Block16() const;
  // Returns the WMMA table features (see kWmma*Feature) the target lacks.
  SmallVector<StringRef, 3> getUnsupportedWmmaFeatures() const;
  bool supportsHwScaledUpcast() const;
  bool supportsHwScaledDowncast() const;
  std::optional<int64_t> getScaledDowncastGroupSize(int64_t packFactor) const;

  bool supportBitwidth16Elementwise() const;
  bool supportBitwidth32Elementwise() const;

private:
  static constexpr char kTargetPrefix[] = "hip:";

  bool atomicsSafeOnFineGrainedMemory() const;

  std::string arch;
  ::mlir::ROCDL::TargetInfo info;
  ISAFamily isaFamily;
};

bool isCDNA(ISAFamily isaFamily);
bool isRDNA(ISAFamily isaFamily);

} // namespace mlir::triton::amdgpu

#endif // TRITON_THIRD_PARTY_AMD_INCLUDE_DIALECT_TRITONAMDGPU_IR_TARGETFEATURES_H_
