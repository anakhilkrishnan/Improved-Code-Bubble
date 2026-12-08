#include <AMReX.H>
#include <incFSI.H>

enum sides
{
    XLO,
    YLO,
    ZLO,
    XHI,
    YHI,
    ZHI
};

int main(int argc, char** argv) 
{
    amrex::Initialize(argc,argv);
    {
        BL_PROFILE("main()");
        amrex::Real start_time = amrex::second();

        mycode::incFSI NS;

        NS.SetXVelBoundaryFunction
        (
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real 
            {
                return 0.0;
            }
        );

        NS.SetYVelBoundaryFunction
        (
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real 
            {
                return 0.0;
            }
        );

        NS.SetZVelBoundaryFunction
        (
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real 
            {
                return 0.0;
            }
        );

        NS.SetPressureBoundaryFunction
        (
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real 
            {
                return 1.0;
            }
        );

		/*
        NS.SetPressureBoundaryFunction
        (
            ZLO,
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real
            {
                return 0.0;
            }
        );
        */

        NS.Initialize();
        NS.Program();

        amrex::Real stop_time = amrex::second() - start_time;
        const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
        amrex::ParallelDescriptor::ReduceRealMax(stop_time,IOProc);

        amrex::PrintToFile("log") << "Run time = " << stop_time << std::endl;
    }
    amrex::Finalize();
    return 0;
}
