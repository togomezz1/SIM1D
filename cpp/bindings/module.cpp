// Puente entre el núcleo en C++ y Python (pybind11).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sim1d/fermi.hpp"
#include "sim1d/solver.hpp"

namespace py = pybind11;
using namespace sim1d;

static py::array_t<double> arr(const std::vector<double>& v) { return py::array_t<double>(v.size(), v.data()); }

PYBIND11_MODULE(_core, m) {
    m.doc() = "Núcleo numérico de SIM1D";
    using nogil = py::call_guard<py::gil_scoped_release>;

    // Nivel de Fermi respecto a la banda [kT] que da una densidad de `ratio` veces la efectiva de estados.
    m.def("fermi_level", &fermi_level, py::arg("ratio"));

    py::class_<Level>(m, "Level")
        .def(py::init<>())
        .def_readwrite("Et", &Level::Et)
        .def_readwrite("sigma_n", &Level::sigma_n)
        .def_readwrite("sigma_p", &Level::sigma_p);

    py::class_<Defect, Level>(m, "Defect")
        .def(py::init<>())
        .def_readwrite("Nt", &Defect::Nt)
        .def_readwrite("more", &Defect::more)
        .def_readwrite("charged", &Defect::charged)
        .def_readwrite("top_charge", &Defect::top_charge);

    py::class_<Layer>(m, "Layer")
        .def(py::init<>())
        .def_readwrite("name", &Layer::name)
        .def_readwrite("thickness", &Layer::thickness)
        .def_readwrite("Eg", &Layer::Eg)
        .def_readwrite("chi", &Layer::chi)
        .def_readwrite("eps", &Layer::eps)
        .def_readwrite("Nc", &Layer::Nc)
        .def_readwrite("Nv", &Layer::Nv)
        .def_readwrite("vth_n", &Layer::vth_n)
        .def_readwrite("vth_p", &Layer::vth_p)
        .def_readwrite("mu_n", &Layer::mu_n)
        .def_readwrite("mu_p", &Layer::mu_p)
        .def_readwrite("Nd", &Layer::Nd)
        .def_readwrite("Na", &Layer::Na)
        .def_readwrite("tau_n", &Layer::tau_n)
        .def_readwrite("tau_p", &Layer::tau_p)
        .def_readwrite("B_rad", &Layer::B_rad)
        .def_readwrite("Cn_auger", &Layer::Cn_auger)
        .def_readwrite("Cp_auger", &Layer::Cp_auger)
        .def_readwrite("ions", &Layer::ions)
        .def_readwrite("ion_diffusion", &Layer::ion_diffusion)
        .def_readwrite("defects", &Layer::defects)
        .def_readwrite("trap_tunnel", &Layer::trap_tunnel)
        .def_readwrite("mass_n", &Layer::mass_n)
        .def_readwrite("mass_p", &Layer::mass_p)
        .def_readwrite("at", &Layer::at)
        .def_readwrite("samples", &Layer::samples)
        .def_readwrite("kinks", &Layer::kinks);

    py::class_<Interface>(m, "Interface")
        .def(py::init<>())
        .def_readwrite("defects", &Interface::defects)
        .def_readwrite("tunnel", &Interface::tunnel)
        .def_readwrite("band_to_band", &Interface::band_to_band)
        .def_readwrite("trap_tunnel", &Interface::trap_tunnel)
        .def_readwrite("mass_n", &Interface::mass_n)
        .def_readwrite("mass_p", &Interface::mass_p);

    py::class_<Contact>(m, "Contact")
        .def(py::init<>())
        .def_readwrite("flat_band", &Contact::flat_band)
        .def_readwrite("work_function", &Contact::work_function)
        .def_readwrite("Sn", &Contact::Sn)
        .def_readwrite("Sp", &Contact::Sp)
        .def_readwrite("tunnel", &Contact::tunnel)
        .def_readwrite("mass_n", &Contact::mass_n)
        .def_readwrite("mass_p", &Contact::mass_p);

    py::class_<MeshOptions>(m, "MeshOptions")
        .def(py::init<>())
        .def_readwrite("h_min", &MeshOptions::h_min)
        .def_readwrite("growth", &MeshOptions::growth)
        .def_readwrite("h_max", &MeshOptions::h_max)
        .def_readwrite("max_drop", &MeshOptions::max_drop);

    py::class_<Device>(m, "Device")
        .def(py::init<>())
        .def_readwrite("T", &Device::T)
        .def_readwrite("fermi_dirac", &Device::fermi_dirac)
        .def_readwrite("layers", &Device::layers)
        .def_readwrite("interfaces", &Device::interfaces)
        .def_readwrite("left", &Device::left)
        .def_readwrite("right", &Device::right)
        .def_readwrite("mesh", &Device::mesh);

    py::class_<Solver>(m, "Solver")
        .def(py::init<const Device&>(), nogil())
        .def("refine", &Solver::refine, py::arg("V"), py::call_guard<py::gil_scoped_release>())
        .def("solve_equilibrium", &Solver::solve_equilibrium, nogil())
        .def("set_generation", &Solver::set_generation, py::arg("per_half_box"))
        .def("set_dark", &Solver::set_dark)
        .def("solve", &Solver::solve, py::arg("V"), nogil())
        .def("set_ions_follow", &Solver::set_ions_follow, py::arg("follow"))
        .def("current", &Solver::current)
        .def("voltage", &Solver::voltage)
        .def("internal_voltage", &Solver::internal_voltage)
        .def("quantum_efficiency", [](Solver& s, const std::vector<double>& absorbed) {
            std::vector<double> qe;
            {
                py::gil_scoped_release release;
                qe = s.quantum_efficiency(absorbed);
            }
            return arr(qe);
        })
        .def("admittance", &Solver::admittance, py::arg("omega"), nogil())
        .def("evolve", &Solver::evolve, py::arg("duration"), py::arg("V"), nogil())
        .def("evolve_open_circuit", &Solver::evolve_open_circuit, py::arg("duration"), nogil())
        .def("set_external", &Solver::set_external, py::arg("Rs"), py::arg("Gsh"))
        .def("set_time_tolerance", &Solver::set_time_tolerance, py::arg("tol"))
        .def("half_boxes", [](const Solver& s) {
            const auto boxes = s.half_boxes();
            std::vector<double> x0, x1;
            std::vector<int> layer;
            for (const HalfBox& b : boxes) layer.push_back(b.layer), x0.push_back(b.x0), x1.push_back(b.x1);
            return py::make_tuple(py::array_t<int>(layer.size(), layer.data()), arr(x0), arr(x1));
        })
        .def("profile", [](const Solver& s) {
            const Profile p = s.profile();
            py::dict d;
            d["x"] = arr(p.x);
            d["Ec"] = arr(p.Ec);
            d["Ev"] = arr(p.Ev);
            d["EFn"] = arr(p.EFn);
            d["EFp"] = arr(p.EFp);
            d["n"] = arr(p.n);
            d["p"] = arr(p.p);
            d["ions"] = arr(p.ions);
            d["rho"] = arr(p.rho);
            d["R_srh"] = arr(p.R_srh);
            d["R_rad"] = arr(p.R_rad);
            d["R_aug"] = arr(p.R_aug);
            d["G"] = arr(p.G);
            d["field"] = arr(p.field);
            d["Jn"] = arr(p.Jn);
            d["Jp"] = arr(p.Jp);
            return d;
        })
        .def("photogenerated_current", &Solver::photogenerated_current)
        .def("current_nonuniformity", &Solver::current_nonuniformity)
        .def_property_readonly("num_nodes", &Solver::num_nodes)
        .def_property_readonly("newton_iterations", &Solver::newton_iterations)
        .def_property_readonly("time_steps", &Solver::time_steps)
        .def_property_readonly("built_in_voltage", &Solver::built_in_voltage)
        .def_property_readonly("forward_on_left", &Solver::forward_on_left);
}
