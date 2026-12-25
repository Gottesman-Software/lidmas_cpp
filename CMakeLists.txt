cmake_minimum_required(VERSION 3.16)
project(lidmas_cpp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(LIDMAS_ENABLE_CUDA "Enable CUDA backend for surface sampling" OFF)

find_package(OpenMP)

add_executable(lidmas
        src/main.cpp
        src/core/BinaryMatrix.cpp
        src/core/PluginRegistry.cpp
        src/core/DecoderRegistry.cpp
        src/core/RegisterDecoders.cpp
        src/core/RegisterPlugins.cpp
        src/decoders/BPDecoderAdapter.cpp
        src/decoders/UnionFindDecoder.cpp
        src/decoders/BeliefPropagation.cpp
        src/models/NeuralWeightModel.cpp
        src/UniformWeightField.cpp
        src/NeuralWeightField.cpp
        src/LLRWeightField.cpp
        include/core/DecoderConfig.h
        include/core/IDecoderPlugin.h
        include/core/PluginRegistry.h
        include/core/DecoderRegistry.h
        include/core/RegisterDecoders.h
        include/core/RegisterPlugins.h
        include/decoder_io/DecoderAdapter.h
        include/decoder_io/DecoderIOReplay.h
        include/decoder_io/DecoderTypes.h
        include/decoder_io/SurfaceDecoderAdapter.h
        include/decoder_io/SurfaceDecoderConfigIO.h
        include/decoders/IDecoder.h
        include/decoders/BPDecoderAdapter.h
        src/decoder_io/SurfaceDecoderAdapter.cpp
        src/decoder_io/DecoderIOReplay.cpp
        src/decoder_io/SurfaceDecoderConfigIO.cpp
        src/utils/Channel.cpp
        src/utils/BSCChannel.cpp
        src/utils/SyndromeUtils.cpp
        src/utils/MatrixIO.cpp
        include/utils/IChannel.h
        include/utils/BSCChannel.h
        include/utils/SyndromeUtils.h
        include/utils/MatrixIO.h
        include/utils/SeedUtils.h
        include/sim/MonteCarlo.h
        src/sim/MonteCarlo.cpp
        include/sim/LDPCSimulation.h
        src/sim/LDPCSimulation.cpp
        include/sim/CSSSimulation.h
        src/sim/CSSSimulation.cpp
        include/sim/CSSThresholdRunner.h
        src/sim/CSSThresholdRunner.cpp
        include/sim/SurfaceSimulation.h
        src/sim/SurfaceSimulation.cpp
        include/sim/SurfaceThresholdRunner.h
        src/sim/SurfaceThresholdRunner.cpp
        include/sim/GpuBench.h
        src/sim/GpuBench.cpp
        include/sim/SmokeTests.h
        src/sim/SmokeTests.cpp
        include/graph/TannerGraph.h
        src/graph/TannerGraph.cpp
        include/graph/GraphDiagnostics.h
        src/graph/GraphDiagnostics.cpp
        include/decoders/BeliefPropagation.h
        src/codes/LDPCGenerator.cpp
        include/codes/LDPCGenerator.h
        src/codes/RepetitionCode.cpp
        include/codes/RepetitionCode.h
        src/codes/ShorCode.cpp
        include/codes/ShorCode.h
        include/qec/CSSDecoder.h
        include/qec/CSSCode.h
        include/qec/CSSSyndrome.h
        include/qec/IQECChannel.h
        include/qec/PauliChannel.h
        include/qec/PauliChannelAdapter.h
        include/qec/LogicalOperators.h
        include/qec/QuantumCSSSimulator.h
        src/qec/CSSDecoder.cpp
        src/qec/CSSCode.cpp
        src/qec/CSSSyndrome.cpp
        src/qec/PauliChannel.cpp
        src/qec/PauliChannelAdapter.cpp
        src/qec/LogicalOperators.cpp
        src/qec/QuantumCSSSimulator.cpp
        src/cv/gaussian_noise.hpp
        src/gkp/gkp_digitizer.hpp
        src/gkp/gkp_flip_probability.hpp
        src/hybrid/hybrid_engine.hpp
        include/surface/SurfaceLattice.h
        src/surface/SurfaceLattice.cpp
        include/surface/SurfaceCode.h
        src/surface/SurfaceCode.cpp
        include/surface/SurfaceSyndrome.h
        src/surface/SurfaceSyndrome.cpp
        include/surface/SurfaceDecoder.h
        src/surface/SurfaceDecoder.cpp
        include/surface/SurfaceCorrection.h
        include/surface/SyndromeGraph.h
        src/surface/SyndromeGraph.cpp
        include/surface/MatchingProblem.h
        src/surface/MatchingProblem.cpp
        include/surface/ISurfaceDecoder.h
        include/surface/ISurfaceDecoderPlugin.h
        include/surface/SurfaceDecoderAdapter.h
        src/surface/SurfaceDecoderAdapter.cpp
        include/surface/SurfacePipeline.h
        src/surface/SurfacePipeline.cpp
        src/surface/ScalingAnalysis.h
        src/surface/ScalingAnalysis.cpp
        include/surface/MWPMStubDecoder.h
        src/surface/MWPMStubDecoder.cpp
        include/surface/BlossomMWPM.h
        src/surface/BlossomMWPM.cpp
        include/surface/MWPMDecoder.h
        src/surface/MWPMDecoder.cpp
        include/surface/CheckGraphDecoding.h
        src/surface/CheckGraphDecoding.cpp
        include/surface/UnionFindDecoder.h
        src/surface/UnionFindDecoder.cpp
        include/plugins/stub/StubSurfacePlugin.h
        src/plugins/stub/StubSurfacePlugin.cpp
        include/plugins/bp/BPPlugin.h
        src/plugins/bp/BPPlugin.cpp
        include/plugins/mwpm/MWPMPlugin.h
        src/plugins/mwpm/MWPMPlugin.cpp
        include/plugins/uf/UnionFindPlugin.h
        src/plugins/uf/UnionFindPlugin.cpp
        include/plugins/neural/NeuralWeightModel.h
        src/plugins/neural/NeuralWeightModel.cpp
        include/plugins/neural/NeuralMWPMPlugin.h
        src/plugins/neural/NeuralMWPMPlugin.cpp
        src/utils/CSVWriter.cpp
        include/utils/CSVWriter.h
)

target_include_directories(lidmas PRIVATE include src)

add_executable(lidmas_surface
        src/surface_main.cpp
        src/core/BinaryMatrix.cpp
        src/decoders/BeliefPropagation.cpp
        src/graph/TannerGraph.cpp
        src/qec/LogicalOperators.cpp
        src/surface/SurfaceLattice.cpp
        src/surface/SurfaceCode.cpp
        src/surface/SurfaceSyndrome.cpp
        src/surface/SurfaceDecoder.cpp
        include/decoders/BeliefPropagation.h
        include/graph/TannerGraph.h
        include/qec/LogicalOperators.h
        include/surface/SurfaceLattice.h
        include/surface/SurfaceCode.h
        include/surface/SurfaceSyndrome.h
        include/surface/SurfaceDecoder.h
)

target_include_directories(lidmas_surface PRIVATE include)

# Install CLI binary into the Python package layout used by scikit-build-core.
# This enables `pip install lidmas` to provide a bundled executable invoked by
# the Python console entrypoint.
install(TARGETS lidmas
        RUNTIME DESTINATION lidmas/_bin
)

# Install Python launcher package files into the wheel so the console entry
# point `lidmas` can import `lidmas.__main__`.
install(FILES
        python/lidmas/__init__.py
        python/lidmas/__main__.py
        DESTINATION lidmas
)

if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found via find_package")
    target_link_libraries(lidmas PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(lidmas_surface PRIVATE OpenMP::OpenMP_CXX)
endif()

if(LIDMAS_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "CUDA backend enabled")
    target_sources(lidmas PRIVATE src/gpu/SurfaceGpuSampler.cu)
    target_link_libraries(lidmas PRIVATE CUDA::cudart CUDA::curand)
    target_compile_definitions(lidmas PRIVATE LIDMAS_CUDA_ENABLED)
else()
    target_sources(lidmas PRIVATE src/gpu/SurfaceGpuSampler_stub.cpp)
endif()

if(NOT OpenMP_CXX_FOUND AND APPLE)
    message(STATUS "Attempting macOS Homebrew libomp fallback...")

    set(LIBOMP_PREFIX "/opt/homebrew/opt/libomp")

    if(EXISTS "${LIBOMP_PREFIX}/lib/libomp.dylib")
        message(STATUS "Found Homebrew libomp at ${LIBOMP_PREFIX}")

        target_compile_options(lidmas PRIVATE -Xpreprocessor -fopenmp)
        target_compile_options(lidmas_surface PRIVATE -Xpreprocessor -fopenmp)

        target_include_directories(lidmas PRIVATE ${LIBOMP_PREFIX}/include)
        target_include_directories(lidmas_surface PRIVATE ${LIBOMP_PREFIX}/include)

        target_link_libraries(lidmas PRIVATE ${LIBOMP_PREFIX}/lib/libomp.dylib)
        target_link_libraries(lidmas_surface PRIVATE ${LIBOMP_PREFIX}/lib/libomp.dylib)

        target_compile_definitions(lidmas PRIVATE LIDMAS_OPENMP_ENABLED)
        target_compile_definitions(lidmas_surface PRIVATE LIDMAS_OPENMP_ENABLED)
    else()
        message(WARNING "Homebrew libomp not found. Running single-threaded.")
    endif()
endif()

# ---------------------------------------------------------------------------
# Optional: lidmas_gkp, surface-GKP engine with exact sparse-blossom MWPM
# (code-capacity, phenomenological, and circuit-level noise).
# Enable with -DLIDMAS_WITH_PYMATCHING=ON (fetches Stim and PyMatching).
# ---------------------------------------------------------------------------
option(LIDMAS_WITH_PYMATCHING "Build lidmas_gkp with PyMatching sparse blossom" OFF)
if(LIDMAS_WITH_PYMATCHING)
    include(FetchContent)
    FetchContent_Declare(stim
        GIT_REPOSITORY https://github.com/quantumlib/Stim.git
        GIT_TAG 1320ad7eac7de34d2e9c70daa44fbc6d84174450)  # pinned by PyMatching v2.2.2
    FetchContent_Declare(pymatching_src
        GIT_REPOSITORY https://github.com/oscarhiggott/PyMatching.git
        GIT_TAG v2.2.2
        SOURCE_SUBDIR do-not-add-subdirectory)
    FetchContent_MakeAvailable(stim pymatching_src)
    target_compile_options(libstim PRIVATE -fno-strict-aliasing -fPIC)

    set(PM_SRC ${pymatching_src_SOURCE_DIR}/src/pymatching)
    add_library(lidmas_pymatching STATIC
        ${PM_SRC}/sparse_blossom/driver/io.cc
        ${PM_SRC}/sparse_blossom/driver/mwpm_decoding.cc
        ${PM_SRC}/sparse_blossom/driver/user_graph.cc
        ${PM_SRC}/sparse_blossom/flooder/graph.cc
        ${PM_SRC}/sparse_blossom/flooder/detector_node.cc
        ${PM_SRC}/sparse_blossom/flooder/graph_fill_region.cc
        ${PM_SRC}/sparse_blossom/flooder/match.cc
        ${PM_SRC}/sparse_blossom/flooder/graph_flooder.cc
        ${PM_SRC}/sparse_blossom/flooder_matcher_interop/compressed_edge.cc
        ${PM_SRC}/sparse_blossom/flooder_matcher_interop/region_edge.cc
        ${PM_SRC}/sparse_blossom/flooder_matcher_interop/mwpm_event.cc
        ${PM_SRC}/sparse_blossom/matcher/alternating_tree.cc
        ${PM_SRC}/sparse_blossom/matcher/mwpm.cc
        ${PM_SRC}/sparse_blossom/tracker/flood_check_event.cc
        ${PM_SRC}/sparse_blossom/search/search_graph.cc
        ${PM_SRC}/sparse_blossom/search/search_detector_node.cc
        ${PM_SRC}/sparse_blossom/search/search_flooder.cc
        ${PM_SRC}/rand/rand_gen.cc)
    target_include_directories(lidmas_pymatching PUBLIC ${pymatching_src_SOURCE_DIR}/src)
    target_link_libraries(lidmas_pymatching PUBLIC libstim)

    add_executable(lidmas_gkp src/gkp_engine/lidmas_gkp.cpp src/gkp_engine/gkp_phenom.cpp
                              src/gkp_engine/gkp_circuit.cpp src/gkp_engine/gkp_d4.cpp)
    target_link_libraries(lidmas_gkp PRIVATE lidmas_pymatching)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(lidmas_gkp PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(lidmas_gkp PRIVATE LIDMAS_OPENMP_ENABLED)
    elseif(APPLE AND EXISTS "/opt/homebrew/opt/libomp/lib/libomp.dylib")
        target_compile_options(lidmas_gkp PRIVATE -Xpreprocessor -fopenmp)
        target_include_directories(lidmas_gkp PRIVATE /opt/homebrew/opt/libomp/include)
        target_link_libraries(lidmas_gkp PRIVATE /opt/homebrew/opt/libomp/lib/libomp.dylib)
        target_compile_definitions(lidmas_gkp PRIVATE LIDMAS_OPENMP_ENABLED)
    endif()
    # Optional MPI: blocks of shots are split over ranks (src/gkp_engine/gkp_mpi.h).
    option(LIDMAS_WITH_MPI "Build lidmas_gkp with MPI rank decomposition" OFF)
    if(LIDMAS_WITH_MPI)
        find_package(MPI REQUIRED COMPONENTS CXX)
        target_link_libraries(lidmas_gkp PRIVATE MPI::MPI_CXX)
        target_compile_definitions(lidmas_gkp PRIVATE LIDMAS_MPI_ENABLED)
    endif()
endif()
