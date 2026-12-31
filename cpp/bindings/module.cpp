// Puente entre el núcleo en C++ y Python (pybind11).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sim1d/solver.hpp"

namespace py = pybind11;
using namespace sim1d;

static py::array_t<double> arr(const std::vector<double>& v) { return py::array_t<double>(v.size(), v.data()); }

PYBIND11_MODULE(_core, m) {
    m.doc() = "Núcleo numérico de SIM1D";
    using nogil = py::call_guard<py::gil_scoped_release>;

    py::enum_<Charge>(m, "Charge")
        .value("donor", Charge::Donor)
        .value("neutral", Charge::Neutral)
        .value("acceptor", Charge::Acceptor);

    py::class_<Defect>(m, "Defect")
        .def(py::init<>())
        .def_readwrite("type", &Defect::type)
        .def_readwrite("Nt", &Defect::Nt)
        .def_readwrite("Et", &Defect::Et)
        .def_readwrite("sigma_n", &Defect::sigma_n)
        .def_readwrite("sigma_p", &Defect::sigma_p);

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
        .def_readwrite("defects", &Layer::defects);

    py::class_<Interface>(m, "Interface").def(py::init<>()).def_readwrite("defects", &Interface::defects);

    py::class_<Contact>(m, "Contact")
        .def(py::init<>())
        .def_readwrite("flat_band", &Contact::flat_band)
        .def_readwrite("work_function", &Contact::work_function)
        .def_readwrite("Sn", &Contact::Sn)
        .def_readwrite("Sp", &Contact::Sp);

    py::class_<MeshOptions>(m, "MeshOptions")
        .def(py::init<>())
        .def_readwrite("h_min", &MeshOptions::h_min)
        .def_readwrite("growth", &MeshOptions::growth)
        .def_readwrite("h_max", &MeshOptions::h_max)
        .def_readwrite("max_drop", &MeshOptions::max_drop);

    py::class_<Device>(m, "Device")
        .def(py::init<>())
        .def_readwrite("T", &Device::T)
        .def_readwrite("layers", &Device::layers)
        .def_readwrite("interfaces", &Device::interfaces)
        .def_readwrite("left", &Device::left)
        .def_readwrite("right", &Device::right)
        .def_readwrite("mesh", &Device::mesh);

    py::class_<Illumination>(m, "Illumination")
        .def(py::init<>())
        .def_readwrite("flux", &Illumination::flux)
        .def_readwrite("alpha", &Illumination::alpha)
        .def_readwrite("reflectance", &Illumination::reflectance)
        .def_readwrite("from_left", &Illumination::from_left);

    py::class_<Solver>(m, "Solver")
        .def(py::init<const Device&>())
        .def("solve_equilibrium", &Solver::solve_equilibrium, nogil())
        .def("set_illumination", &Solver::set_illumination)
        .def("set_dark", &Solver::set_dark)
        .def("solve", &Solver::solve, py::arg("V"), nogil())
        .def("current", &Solver::current)
        .def("voltage", &Solver::voltage)
        .def("quantum_efficiency", [](Solver& s, const Illumination& probe) {
            std::vector<double> qe;
            {
                py::gil_scoped_release release;
                qe = s.quantum_efficiency(probe);
            }
            return arr(qe);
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
        .def_property_readonly("built_in_voltage", &Solver::built_in_voltage)
        .def_property_readonly("forward_on_left", &Solver::forward_on_left);
}
