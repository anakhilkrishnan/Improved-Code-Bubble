#include <AMReX.H>
#include <incFSI.H>
#include <AMReX_ParmParse.H>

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
        
        //! Set boundary functions
        //! Wall at ZLO face and all other boundaries are free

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

		//! set all dirichlet 1
        NS.SetPressureBoundaryFunction
        (
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real 
            {
                return 1.0;
            }
        );

        //! overwrite at ZLO face (need homogeneous neumann)
        NS.SetPressureBoundaryFunction
        (
            ZLO,
            [](amrex::Real x, amrex::Real y, amrex::Real z, amrex::Real t) -> amrex::Real 
            {
                return 0.0;
            }
        );

        //! Initialise Pressure field
        // {
        //     const amrex::Real &xc = interfaces[0]->Xcp();
        //     const amrex::Real &yc = interfaces[0]->Ycp();
        //     amrex::Real Rad = 1.0;
        //     amrex::Real P_Int0 = 10.0;
        //     {
        //         amrex::ParmParse pp1("bubble");
        //         pp1.query("radius", Rad);
        //         pp1.query("P_interface0", P_Int0);
        //     }

        //     NS.setInitPressure
        //     (
        //         [&](amrex::Real x, amrex::Real y, amrex::Real t) -> amrex::Real 
        //         {
        //             amrex::Real r = std::hypot(x-xc, y-yc);
        //             amrex::Real fact = 2.0 * Rad / (r + Rad);
        //             return (P_Int0 - 1.0) * fact + 1.0;
        //         }
        //     );
        // }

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
