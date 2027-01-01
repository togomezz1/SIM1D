// Puente entre el núcleo en C++ y Python (pybind11).
#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sim1d/fermi.hpp"
#include "sim1d/solver.hpp"
#include "sim1d/solver2d.hpp"

namespace py = pybind11;
using namespace sim1d;

static py::array_t<double> arr(const std::vector<double>& v) { return py::array_t<double>(v.size(), v.data()); }

static py::tuple boxes(const std::vector<HalfBox>& all) {
    std::vector<double> x0, x1;
    std::vector<int> layer;
    for (const HalfBox& b : all) layer.push_back(b.layer), x0.push_back(b.x0), x1.push_back(b.x1);
    return py::make_tuple(py::array_t<int>(layer.size(), layer.data()), arr(x0), arr(x1));
}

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
        .def("half_boxes", [](const Solver& s) { return boxes(s.half_boxes()); })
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

    // ---- dos dimensiones

    py::class_<Span>(m, "Span")
        .def(py::init<>())
        .def_readwrite("start", &Span::from)
        .def_readwrite("end", &Span::to)
        .def_readwrite("left_face", &Span::left_face)
        .def_readwrite("transparent", &Span::transparent);

    py::class_<Surface>(m, "Surface")
        .def(py::init<>())
        .def_readwrite("Sn", &Surface::Sn)
        .def_readwrite("Sp", &Surface::Sp);

    py::class_<Grain>(m, "Grain")
        .def(py::init<>())
        .def_readwrite("at", &Grain::at)
        .def_readwrite("start", &Grain::from)
        .def_readwrite("end", &Grain::to)
        .def_readwrite("defects", &Grain::defects);

    py::class_<Lateral>(m, "Lateral")
        .def(py::init<>())
        .def_readwrite("width", &Lateral::width)
        .def_readwrite("left", &Lateral::left)
        .def_readwrite("right", &Lateral::right)
        .def_readwrite("left_surface", &Lateral::left_surface)
        .def_readwrite("right_surface", &Lateral::right_surface)
        .def_readwrite("grains", &Lateral::grains)
        .def_readwrite("light_from_left", &Lateral::light_from_left)
        .def_readwrite("depth", &Lateral::depth)
        .def_readwrite("across", &Lateral::across);

    // Los métodos que comparte con Solver se llaman igual: así los barridos y la óptica sirven para los dos.
    py::class_<Solver2D>(m, "Solver2D")
        .def(py::init<const Device&, const Lateral&>(), py::arg("device"), py::arg("lateral"), nogil())
        .def("solve_equilibrium", &Solver2D::solve_equilibrium, nogil())
        .def("set_generation", &Solver2D::set_generation, py::arg("per_half_box"))
        .def("set_dark", &Solver2D::set_dark)
        .def("solve", &Solver2D::solve, py::arg("V"), nogil())
        .def("current", &Solver2D::current)
        .def("voltage", &Solver2D::voltage)
        .def("internal_voltage", &Solver2D::internal_voltage)
        .def("set_external", &Solver2D::set_external, py::arg("Rs"), py::arg("Gsh"))
        .def("set_threads", &Solver2D::set_threads, py::arg("count"))
        .def("set_linear_method", &Solver2D::set_linear_method, py::arg("method"))
        .def("half_boxes", [](const Solver2D& s) { return boxes(s.half_boxes()); })
        .def("profile", [](const Solver2D& s) {
            const Map p = s.profile();
            const auto grid = [&](const std::vector<double>& v) { return py::array_t<double>({p.x.size(), p.y.size()}, v.data()); };
            py::dict d;
            d["x"] = arr(p.x);
            d["y"] = arr(p.y);
            d["Ec"] = grid(p.Ec);
            d["Ev"] = grid(p.Ev);
            d["EFn"] = grid(p.EFn);
            d["EFp"] = grid(p.EFp);
            d["n"] = grid(p.n);
            d["p"] = grid(p.p);
            d["rho"] = grid(p.rho);
            d["R_srh"] = grid(p.R_srh);
            d["R_rad"] = grid(p.R_rad);
            d["R_aug"] = grid(p.R_aug);
            d["G"] = grid(p.G);
            d["field"] = grid(p.field);
            d["field_y"] = grid(p.field_y);
            d["Jn"] = grid(p.Jn);
            d["Jp"] = grid(p.Jp);
            d["Jn_y"] = grid(p.Jn_y);
            d["Jp_y"] = grid(p.Jp_y);
            d["flow"] = grid(p.flow);
            return d;
        })
        .def("quantum_efficiency", [](Solver2D& s, const std::vector<double>& absorbed) {
            std::vector<double> qe;
            {
                py::gil_scoped_release release;
                qe = s.quantum_efficiency(absorbed);
            }
            return arr(qe);
        }, py::arg("absorbed"))
        .def("photogenerated_current", &Solver2D::photogenerated_current)
        .def("current_nonuniformity", &Solver2D::current_nonuniformity)
        .def_property_readonly("num_nodes", &Solver2D::num_nodes)
        .def_property_readonly("depth_nodes", &Solver2D::depth_nodes)
        .def_property_readonly("lateral_nodes", &Solver2D::lateral_nodes)
        .def_property_readonly("newton_iterations", &Solver2D::newton_iterations)
        .def_property_readonly("factorizations", &Solver2D::factorizations)
        .def_property_readonly("built_in_voltage", &Solver2D::built_in_voltage)
        .def_property_readonly("forward_on_left", &Solver2D::forward_on_left);
}
