// principal_cve_pybind.cpp
// pybind11 bindings of the principal-space update (principal_cve.h), registered in the module
// _cohesive_viscoelastic_kernels_cpp by bind_principal_cve: the point functions over arrays of
// points and the class PrincipalCohesiveViscoElasticKernels. femcubes.solids._principal_cve is
// their Python interface (validation, constants and the array shapes of its functions).

#include "principal_cve.h"
#include "pybind_arrays.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace cohesive_viscoelastic {
namespace principal {

namespace {

using bindings::InputArray;
using bindings::OutputArray;
using bindings::points_of;
using bindings::require_size;

/// A property of n points: one value for all of them, or one value per point.
struct Values {
    const double*  data;
    std::ptrdiff_t stride;
    double operator[](py::ssize_t i) const { return data[i * stride]; }
};

Values values(const InputArray& array, py::ssize_t n, const char* name) {
    Values v{};
    v.data = bindings::property(array, n, name, v.stride);
    return v;
}

py::array_t<double> new_array(py::ssize_t n, py::ssize_t width) {
    return py::array_t<double>(std::vector<py::ssize_t>{n, width});
}

py::array_t<double> new_vector(py::ssize_t n) { return py::array_t<double>(std::vector<py::ssize_t>{n}); }

// --------------------------------------------------------------------------
//  Point functions over arrays of points
// --------------------------------------------------------------------------

py::array_t<double> principal_values_of(const InputArray& mandel) {
    const py::ssize_t n = points_of(mandel, 6, "mandel");
    py::array_t<double> out = new_array(n, 3);
    for (py::ssize_t i = 0; i < n; ++i)
        principal_values(mandel.data() + 6 * i, out.mutable_data() + 3 * i);
    return out;
}

py::array_t<double> strength_ratio_of(const InputArray& stress, const InputArray& damage, const InputArray& A,
                                      const InputArray& B, bool opening_only) {
    const py::ssize_t n = points_of(stress, 6, "stress");
    const Values d = values(damage, n, "damage"), a = values(A, n, "A"), b = values(B, n, "B");
    py::array_t<double> out = new_vector(n);
    for (py::ssize_t i = 0; i < n; ++i)
        out.mutable_data()[i] = strength_ratio(stress.data() + 6 * i, d[i], a[i], b[i], opening_only);
    return out;
}

py::array_t<double> crack_frame_indicator_of(const InputArray& principal_stress, const InputArray& f_t) {
    const py::ssize_t n = points_of(principal_stress, 3, "stress");
    const Values f = values(f_t, n, "f_t");
    py::array_t<double> out = new_vector(n);
    for (py::ssize_t i = 0; i < n; ++i)
        out.mutable_data()[i] = crack_frame_indicator(principal_stress.data() + 3 * i, f[i]);
    return out;
}

py::array_t<double> inverse3_of(const InputArray& matrices) {
    const py::ssize_t n = points_of(matrices, 9, "matrices");
    py::array_t<double> out = new_array(n, 9);
    for (py::ssize_t i = 0; i < n; ++i)
        inverse3(matrices.data() + 9 * i, out.mutable_data() + 9 * i);
    return out;
}

py::tuple principal_state_of(const InputArray& e, const InputArray& damage, const InputArray& lame,
                             const InputArray& shear, const InputArray& A, const InputArray& B) {
    const py::ssize_t n = points_of(e, 3, "e");
    const Values d = values(damage, n, "d"), l = values(lame, n, "lame"), s = values(shear, n, "shear");
    const Values a = values(A, n, "A"), b = values(B, n, "B");
    py::array_t<double> sigma = new_array(n, 3), eta = new_array(n, 3), D = new_array(n, 9), pot = new_vector(n);
    for (py::ssize_t i = 0; i < n; ++i) {
        const PrincipalState st = principal_state(e.data() + 3 * i, d[i], l[i], s[i], a[i], b[i]);
        std::copy(st.sigma, st.sigma + 3, sigma.mutable_data() + 3 * i);
        std::copy(st.eta, st.eta + 3, eta.mutable_data() + 3 * i);
        std::copy(st.D, st.D + 9, D.mutable_data() + 9 * i);
        pot.mutable_data()[i] = st.potential;
    }
    return py::make_tuple(sigma, eta, D, pot);
}

py::tuple coupled_state_of(const InputArray& e, const InputArray& damage, const InputArray& v0,
                           const InputArray& creep, double n_exp, const InputArray& lame, const InputArray& shear,
                           const InputArray& A, const InputArray& B, const py::object& start, double tol,
                           int max_iter, double roundoff) {
    const py::ssize_t n = points_of(e, 3, "e");
    require_size(v0, 3 * n, "v0");
    const Values d = values(damage, n, "d"), c = values(creep, n, "creep"), l = values(lame, n, "lame");
    const Values s = values(shear, n, "shear"), a = values(A, n, "A"), b = values(B, n, "B");
    InputArray start_sigma, start_eta, start_D, start_pot;
    const bool has_start = !start.is_none();
    if (has_start) {
        const py::tuple items = start.cast<py::tuple>();
        if (items.size() != 4)
            throw std::invalid_argument("start must be the result (sigma, eta, D, F) of principal_state.");
        start_sigma = items[0].cast<InputArray>();
        start_eta = items[1].cast<InputArray>();
        start_D = items[2].cast<InputArray>();
        start_pot = items[3].cast<InputArray>();
        require_size(start_sigma, 3 * n, "start sigma");
        require_size(start_eta, 3 * n, "start eta");
        require_size(start_D, 9 * n, "start D");
        require_size(start_pot, n, "start F");
    }
    py::array_t<double> sigma = new_array(n, 3), eta = new_array(n, 3), D = new_array(n, 9), pot = new_vector(n);
    py::array_t<double> v = new_array(n, 3);
    py::array_t<bool> converged(std::vector<py::ssize_t>{n});
    for (py::ssize_t i = 0; i < n; ++i) {
        PrincipalState known{};
        if (has_start) {
            std::copy(start_sigma.data() + 3 * i, start_sigma.data() + 3 * i + 3, known.sigma);
            std::copy(start_eta.data() + 3 * i, start_eta.data() + 3 * i + 3, known.eta);
            std::copy(start_D.data() + 9 * i, start_D.data() + 9 * i + 9, known.D);
            known.potential = start_pot.data()[i];
            std::fill(known.theta, known.theta + 3, std::numeric_limits<double>::quiet_NaN());
        }
        const CoupledState st = coupled_state(e.data() + 3 * i, d[i], v0.data() + 3 * i, c[i], n_exp, l[i], s[i],
                                              a[i], b[i], has_start ? &known : nullptr, tol, max_iter, roundoff);
        std::copy(st.state.sigma, st.state.sigma + 3, sigma.mutable_data() + 3 * i);
        std::copy(st.state.eta, st.state.eta + 3, eta.mutable_data() + 3 * i);
        std::copy(st.state.D, st.state.D + 9, D.mutable_data() + 9 * i);
        pot.mutable_data()[i] = st.state.potential;
        std::copy(st.v, st.v + 3, v.mutable_data() + 3 * i);
        converged.mutable_data()[i] = st.converged;
    }
    return py::make_tuple(sigma, eta, D, pot, v, converged);
}

/// The dict of crack_frame_state.
template <class Solve>
py::dict responses(py::ssize_t n, Solve&& solve) {
    py::array_t<double> stress = new_array(n, 6), eta = new_array(n, 6), tangent = new_array(n, 36);
    py::array_t<double> potential = new_vector(n), drive = new_vector(n), energy = new_vector(n);
    py::array_t<double> opening = new_vector(n), plane = new_array(n, 6);
    for (py::ssize_t i = 0; i < n; ++i) {
        const Response r = solve(i);
        std::copy(r.stress, r.stress + 6, stress.mutable_data() + 6 * i);
        std::copy(r.eta, r.eta + 6, eta.mutable_data() + 6 * i);
        std::copy(r.tangent, r.tangent + 36, tangent.mutable_data() + 36 * i);
        potential.mutable_data()[i] = r.potential;
        drive.mutable_data()[i] = r.drive;
        energy.mutable_data()[i] = r.elastic_energy;
        opening.mutable_data()[i] = r.opening;
        std::copy(r.plane, r.plane + 6, plane.mutable_data() + 6 * i);
    }
    py::dict out;
    out["stress"] = stress;
    out["eta"] = eta;
    out["tangent"] = tangent.reshape(std::vector<py::ssize_t>{n, 6, 6});
    out["potential"] = potential;
    out["drive"] = drive;
    out["elastic_energy"] = energy;
    out["opening"] = opening;
    out["plane"] = plane;
    return out;
}

py::dict crack_frame_state_of(const InputArray& e, const InputArray& damage, const InputArray& lame,
                              const InputArray& shear, const InputArray& f_t, const InputArray& f_s,
                              const InputArray& f_c, const InputArray& normal, double release, double tol,
                              int max_iter) {
    const py::ssize_t n = points_of(e, 6, "e");
    require_size(normal, 3 * n, "normal");
    const Values d = values(damage, n, "d"), l = values(lame, n, "lame"), s = values(shear, n, "shear");
    const Values ft = values(f_t, n, "f_t"), fs = values(f_s, n, "f_s"), fc = values(f_c, n, "f_c");
    return responses(n, [&](py::ssize_t i) {
        return crack_frame_state(e.data() + 6 * i, d[i], l[i], s[i], ft[i], fs[i], fc[i], normal.data() + 3 * i,
                                 release, tol, max_iter);
    });
}

py::tuple crack_normals_of(const InputArray& plane) {
    const py::ssize_t n = points_of(plane, 6, "plane");
    py::array_t<double> normal = new_array(n, 3);
    py::array_t<bool> has(std::vector<py::ssize_t>{n});
    for (py::ssize_t i = 0; i < n; ++i)
        has.mutable_data()[i] = crack_normal(plane.data() + 6 * i, normal.mutable_data() + 3 * i);
    return py::make_tuple(normal, has);
}

py::tuple orientation_normals_of(const InputArray& orientation, double minimum, double ratio) {
    const py::ssize_t n = points_of(orientation, 6, "orientation");
    py::array_t<double> normal = new_array(n, 3);
    py::array_t<bool> defined(std::vector<py::ssize_t>{n});
    for (py::ssize_t i = 0; i < n; ++i)
        defined.mutable_data()[i] = orientation_normal(orientation.data() + 6 * i, minimum, ratio,
                                                       normal.mutable_data() + 3 * i);
    return py::make_tuple(normal, defined);
}

// --------------------------------------------------------------------------
//  Update
// --------------------------------------------------------------------------

class PrincipalCVEKernelRunner {
public:
    PrincipalCVEKernelRunner(const std::string& failure_type, double kappa, double n_exp, double f_s,
                             double k_release, double kappa_s, bool plane_stress, const py::object& creep_table,
                             double creep_tol, int creep_max_iter)
        : plane_stress_(plane_stress) {
        if (failure_type == "r2_opening")
            constants_.failure_type = FailureType::OPENING;
        else if (failure_type == "r2_crack_frame")
            constants_.failure_type = FailureType::CRACK_FRAME;
        else
            throw std::invalid_argument("The principal-space update solves r2_opening and r2_crack_frame, not "
                                        + failure_type + ".");
        constants_.kappa = kappa;
        constants_.n_exp = n_exp;
        constants_.f_s = f_s;
        constants_.k_release = k_release;
        constants_.kappa_s = kappa_s;
        constants_.creep = !creep_table.is_none();
        if (constants_.creep) {
            if (constants_.failure_type == FailureType::CRACK_FRAME)
                throw std::invalid_argument("r2_crack_frame is not implemented with creep.");
            const py::tuple table = creep_table.cast<py::tuple>();
            if (table.size() != 3)
                throw std::invalid_argument("creep_table must be (axis, s_v, ds_v) of creep_only_table.");
            const InputArray axis = table[0].cast<InputArray>();
            s_v_ = table[1].cast<InputArray>();
            ds_v_ = table[2].cast<InputArray>();
            require_size(axis, 2, "creep table axis");
            if (s_v_.size() < 2 || ds_v_.size() != s_v_.size() || !(axis.data()[1] > 0.0))
                throw std::invalid_argument("The creep-only table needs two or more values of s_v and ds_v and a "
                                            "positive step.");
            // the creep-only state: the reduced update of r2_voldev with unreachable strengths
            creep_only_.material = reduced::make_material(3, "r2_voldev", n_exp, 2.0e30, kappa, 1.0, 0.0, 0.0);
            creep_only_.table = {axis.data()[0], axis.data()[1], static_cast<std::size_t>(s_v_.size()), s_v_.data(),
                                 ds_v_.data()};
            creep_only_.settings = {creep_tol, creep_max_iter, 0.0, 0};
        }
    }

    void call(OutputArray strain, double dt, const InputArray& damage, const InputArray& lame,
              const InputArray& shear, const InputArray& f_t, const InputArray& viscosity, const InputArray& f_c,
              const InputArray& A, const InputArray& B, OutputArray stress, OutputArray eta, OutputArray strain_v,
              const InputArray& strain_v_old, OutputArray tangent, OutputArray elastic_energy, OutputArray psi,
              OutputArray lambda_v, OutputArray lambda_c, const InputArray& lambda_c_old,
              const py::object& orientation, double plane_stress_tol, double plane_stress_roundoff,
              int plane_stress_max_iter, double coupled_tol, double coupled_roundoff, int coupled_max_iter,
              double crack_frame_tol, int crack_frame_max_iter) const {
        const py::ssize_t n = damage.size();
        const int slots =
            constants_.failure_type == FailureType::CRACK_FRAME ? CRACK_HISTORY_SLOTS : OPENING_HISTORY_SLOTS;
        require_size(strain, 6 * n, "strain");
        require_size(strain_v_old, 6 * n, "strain_v_old");
        require_size(stress, 6 * n, "stress");
        require_size(eta, 6 * n, "eta");
        require_size(strain_v, 6 * n, "strain_v");
        require_size(tangent, 36 * n, "tangent");
        require_size(elastic_energy, n, "elastic_energy");
        require_size(psi, n, "psi");
        require_size(lambda_v, n, "lambda_v");
        require_size(lambda_c, slots * n, "lambda_c");
        require_size(lambda_c_old, slots * n, "lambda_c_old");
        InputArray orientation_array;
        const double* orientation_data = nullptr;
        if (!orientation.is_none()) {
            if (constants_.failure_type != FailureType::CRACK_FRAME)
                throw std::invalid_argument("r2_opening takes no orientation.");
            orientation_array = orientation.cast<InputArray>();
            require_size(orientation_array, 6 * n, "orientation");
            orientation_data = orientation_array.data();
        }
        if (n == 0)
            return;
        PropertyArrays properties{};
        properties.lame = bindings::property(lame, n, "lame", properties.lame_stride);
        properties.shear = bindings::property(shear, n, "shear", properties.shear_stride);
        properties.f_t = bindings::property(f_t, n, "f_t", properties.f_t_stride);
        properties.viscosity = bindings::property(viscosity, n, "viscosity", properties.viscosity_stride);
        properties.f_c = bindings::property(f_c, n, "f_c", properties.f_c_stride);
        properties.A = bindings::property(A, n, "A", properties.A_stride);
        properties.B = bindings::property(B, n, "B", properties.B_stride);
        const Settings settings{plane_stress_tol, plane_stress_roundoff, plane_stress_max_iter, coupled_tol,
                                coupled_roundoff, coupled_max_iter, crack_frame_tol, crack_frame_max_iter};
        update_points(constants_, settings, constants_.creep ? &creep_only_ : nullptr, plane_stress_, properties, n,
                      strain.mutable_data(), dt, damage.data(), strain_v_old.data(), stress.mutable_data(),
                      eta.mutable_data(), strain_v.mutable_data(), tangent.mutable_data(),
                      elastic_energy.mutable_data(), psi.mutable_data(), lambda_v.mutable_data(),
                      lambda_c.mutable_data(), lambda_c_old.data(), orientation_data);
    }

private:
    Constants  constants_{};
    bool       plane_stress_;
    CreepOnly  creep_only_{};
    InputArray s_v_;     // owns (or shares) the table values that creep_only_.table views
    InputArray ds_v_;
};

} // namespace

} // namespace principal
} // namespace cohesive_viscoelastic

void bind_principal_cve(py::module_& m) {
    namespace cp = cohesive_viscoelastic::principal;

    m.def("principal_values", &cp::principal_values_of, py::arg("mandel"),
          "Principal values (n, 3), largest first, of the symmetric tensors of the Mandel vectors (6 per point).");
    m.def("principal_strength_ratio", &cp::strength_ratio_of, py::arg("stress"), py::arg("damage"), py::arg("A"),
          py::arg("B"), py::arg("opening_only"),
          "Stress (6 per point) relative to the strength surface of d sqrt(A tr(eta)^2 + B |dev eta|^2); damage, A "
          "and B hold one value or one per point.");
    m.def("crack_frame_indicator", &cp::crack_frame_indicator_of, py::arg("stress"), py::arg("f_t"),
          "Strength indicator of r2_crack_frame for intact material: the norm of the tensile principal stresses (3 "
          "per point) over f_t (one value or one per point), minus 1.");
    m.def("principal_inverse3", &cp::inverse3_of, py::arg("matrices"),
          "Inverses (n, 9) of the 3 x 3 matrices (9 values per point, row major) from the adjugate; non-finite "
          "entries for a singular matrix.");
    m.def("principal_state", &cp::principal_state_of, py::arg("e"), py::arg("d"), py::arg("lame"),
          py::arg("shear"), py::arg("A"), py::arg("B"),
          "Principal-space solution of r2_opening for the trial principal strains e (3 per point): (sigma (n, 3), "
          "eta (n, 3), D (n, 9), F (n)). d, lame, shear, A and B hold one value or one per point.");
    m.def("principal_coupled_state", &cp::coupled_state_of, py::arg("e"), py::arg("d"), py::arg("v0"),
          py::arg("creep"), py::arg("n_exp"), py::arg("lame"), py::arg("shear"), py::arg("A"), py::arg("B"),
          py::arg("start"), py::arg("tol"), py::arg("max_iter"), py::arg("roundoff"),
          "Principal-space solution with creep from the principal creep increments v0: (sigma, eta, D, F, v, "
          "converged). start is principal_state(e - v0) or None.");
    m.def("crack_frame_state", &cp::crack_frame_state_of, py::arg("e"), py::arg("d"), py::arg("lame"),
          py::arg("shear"), py::arg("f_t"), py::arg("f_s"), py::arg("f_c"), py::arg("normal"), py::arg("release"),
          py::arg("tol"), py::arg("max_iter"),
          "r2_crack_frame at points with a crack of unit normal (3 per point) for the Mandel trial strains e: a "
          "dict of stress, eta, tangent (n, 6, 6), potential, drive, elastic_energy, opening and plane.");
    m.def("crack_normals", &cp::crack_normals_of, py::arg("plane"),
          "Crack normals (n, 3) of the stored Mandel vectors of n n^T (6 per point), and which points have one.");
    m.def("orientation_normals", &cp::orientation_normals_of, py::arg("orientation"), py::arg("minimum"),
          py::arg("ratio"),
          "Largest principal directions (n, 3) of the orientation tensors (6 per point), and where the largest "
          "principal value exceeds minimum and ratio times the next one.");

    py::class_<cp::PrincipalCVEKernelRunner>(m, "PrincipalCohesiveViscoElasticKernels",
        "Principal-space update of Solid:Cohesive_ViscoElastic for r2_opening and r2_crack_frame "
        "(femcubes.solids._principal_cve.PrincipalCVEUpdate is its Python interface).")
        .def(py::init<const std::string&, double, double, double, double, double, bool, const py::object&, double,
                      int>(),
             py::arg("failure_type"), py::arg("kappa"), py::arg("n_exp"), py::arg("f_s"), py::arg("k_release"),
             py::arg("kappa_s"), py::arg("plane_stress"), py::arg("creep_table"), py::arg("creep_tol"),
             py::arg("creep_max_iter"),
             "Constants that are the same for all points. creep_table is (axis, s_v, ds_v) of creep_only_table "
             "with creep and None without; creep_tol and creep_max_iter are those of the reduced creep-only update.")
        .def("__call__", &cp::PrincipalCVEKernelRunner::call,
             py::arg("strain").noconvert(), py::arg("dt"), py::arg("damage"), py::arg("lame"), py::arg("shear"),
             py::arg("f_t"), py::arg("viscosity"), py::arg("f_c"), py::arg("A"), py::arg("B"),
             py::arg("stress").noconvert(), py::arg("eta").noconvert(), py::arg("strain_v").noconvert(),
             py::arg("strain_v_old"), py::arg("tangent").noconvert(), py::arg("elastic_energy").noconvert(),
             py::arg("psi").noconvert(), py::arg("lambda_v").noconvert(), py::arg("lambda_c").noconvert(),
             py::arg("lambda_c_old"), py::arg("orientation"), py::arg("plane_stress_tol"),
             py::arg("plane_stress_roundoff"), py::arg("plane_stress_max_iter"), py::arg("coupled_tol"),
             py::arg("coupled_roundoff"), py::arg("coupled_max_iter"), py::arg("crack_frame_tol"),
             py::arg("crack_frame_max_iter"),
             "Update all points in place (flat arrays: 6 values per point for strain, stress, eta, strain_v, "
             "strain_v_old and orientation, 36 for tangent, the history slots of the failure type for lambda_c and "
             "lambda_c_old). lame, shear, f_t, viscosity, f_c, A and B hold one value, or one value per point. With "
             "plane stress, strain[2] is overwritten with e_zz. Arrays written in place must be C-contiguous "
             "float64.");
}
