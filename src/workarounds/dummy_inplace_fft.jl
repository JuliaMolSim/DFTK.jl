# A dummy wrapper around an out-of-place FFT plan to make it appear in-place
# This is needed for some FFT implementations, which do not have in-place plans
struct DummyInplace{opFFT}
    fft::opFFT
end

LinearAlgebra.mul!(Y, p::DummyInplace, X) = copyto!(Y, p.fft * X)
Base.length(p::DummyInplace) = length(p.fft)
