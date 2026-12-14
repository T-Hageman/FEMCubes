// reduced_cve_pybind.cpp
// pybind11 bindings of the reduced update (reduced_cve.h), registered in the module
// _cohesive_viscoelastic_kernels_cpp by bind_reduced_cve:
//   ReducedCohesiveViscoElasticKernels - constants at construction, point loop in __call__
//   condense_zz                        - plane-stress condensation of tangents in place

#include "reduced_cve.h"
#include "pybind_arrays.h"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace cohesive_viscoelastic {
namespace reduced {

using bindings::InputArray;
using bindings::OutputArray;
using bindings::property;
using bindings::require_size;

class ReducedCVEKernelRunner {
public:
    ReducedCVEKernelRunner(int nd, const std::string& failure_type, double n_exp, double f_s, double kappa,
                           double G2_over_G1, double DP_phi, double DP_q, bool plane_stress,
                           const InputArray& creep_table_axis, const InputArray& creep_table_s_v,
                           const InputArray& creep_table_ds_v, double tol, int max_iter, double plane_stress_tol,
                           int plane_stress_max_iter)
        : material_(make_material(nd, failure_type, n_exp, f_s, kappa, G2_over_G1, DP_phi, DP_q)),
          settings_{tol, max_iter, plane_stress_tol, plane_stress_max_iter},
          plane_stress_(plane_stress),
          s_v_(creep_table_s_v),
          ds_v_(creep_table_ds_v) {
        if (plane_stress && nd != 3)
            throw std::invalid_argument("Plane stress needs the 3-D (nd = 3) reduced material.");
        require_size(creep_table_axis, 2, "creep_table_axis");
        if (s_v_.size() < 2 || ds_v_.size() != s_v_.size() || !(creep_table_axis.data()[1] > 0.0))
            throw std::invalid_argument("The creep-only table needs two or more values of s_v and ds_v and a "
                                        "positive step.");
        table_ = {creep_table_axis.data()[0], creep_table_axis.data()[1], static_cast<std::size_t>(s_v_.size()),
                  s_v_.data(), ds_v_.data()};
    }

    /// Update of all points in place, see update_points; returns which points failed.
    py::array_t<bool> call(OutputArray strains, double dt, const InputArray& dam, const InputArray& lame,
                           const InputArray& shear, const InputArray& bulk, const InputArray& viscosity,
                           const InputArray& f_t, OutputArray stress, OutputArray eta_c, OutputArray strain_v,
                           const InputArray& ep_old, OutputArray dsigma_dstrain, OutputArray E_elastic,
                           OutputArray E_psi, OutputArray lambda_v_field, OutputArray lambda_c_field) const {
        const py::ssize_t n = dam.size();
        require_size(strains, 6 * n, "strains");
        require_size(ep_old, 6 * n, "ep_old");
        require_size(stress, 6 * n, "stress");
        require_size(eta_c, 6 * n, "eta_c");
        require_size(strain_v, 6 * n, "strain_v");
        require_size(dsigma_dstrain, 36 * n, "dsigma_dstrain");
        require_size(E_elastic, n, "E_elastic");
        require_size(E_psi, n, "E_psi");
        require_size(lambda_v_field, n, "lambda_v_field");
        require_size(lambda_c_field, 2 * n, "lambda_c_field");
        py::array_t<bool> failed(n);
        if (n == 0)
            return failed;
        PropertyArrays properties{};
        properties.lame = property(lame, n, "lame", properties.lame_stride);
        properties.shear = property(shear, n, "shear", properties.shear_stride);
        properties.bulk = property(bulk, n, "bulk", properties.bulk_stride);
        properties.viscosity = property(viscosity, n, "viscosity", properties.viscosity_stride);
        properties.f_t = property(f_t, n, "f_t", properties.f_t_stride);
        update_points(material_, settings_, table_, plane_stress_, properties, n, strains.mutable_data(), dt,
                      dam.data(), ep_old.data(), stress.mutable_data(), eta_c.mutable_data(),
                      strain_v.mutable_data(), dsigma_dstrain.mutable_data(), E_elastic.mutable_data(),
                      E_psi.mutable_data(), lambda_v_field.mutable_data(), lambda_c_field.mutable_data(),
                      failed.mutable_data());
        return failed;
    }

private:
    Material   material_;
    Settings   settings_;
    bool       plane_stress_;
    InputArray s_v_;     // owns (or shares) the table values that table_ views
    InputArray ds_v_;
    CreepTable table_;
};

void condense_zz_tangents(OutputArray tangents) {
    if (tangents.size() % 36 != 0)
        throw std::invalid_argument("condense_zz needs 36 tangent values per point.");
    double* data = tangents.mutable_data();
    for (py::ssize_t i = 0; i < tangents.size() / 36; ++i)
        condense_zz(data + 36 * i);
}

} // namespace reduced
} // namespace cohesive_viscoelastic

void bind_reduced_cve(py::module_& m) {
    using cohesive_viscoelastic::reduced::ReducedCVEKernelRunner;

    py::class_<ReducedCVEKernelRunner>(m, "ReducedCohesiveViscoElasticKernels",
        "Reduced (invariant) update of Solid:Cohesive_ViscoElastic for r1, r1_DP, r2_coaxial, r2_coaxial_DP, "
        "r2_voldev and r2_voldev_DP (femcubes.solids._reduced_cve.ReducedCVEUpdate is its Python interface).")
        .def(py::init<int, const std::string&, double, double, double, double, double, double, bool,
                      const cohesive_viscoelastic::reduced::InputArray&,
                      const cohesive_viscoelastic::reduced::InputArray&,
                      const cohesive_viscoelastic::reduced::InputArray&, double, int, double, int>(),
             py::arg("nd"), py::arg("failureType"), py::arg("n_exp"), py::arg("f_s"), py::arg("kappa"),
             py::arg("G2_over_G1"), py::arg("DP_phi"), py::arg("DP_q"), py::arg("plane_stress"),
             py::arg("creep_table_axis"), py::arg("creep_table_s_v"), py::arg("creep_table_ds_v"),
             py::arg("tol"), py::arg("max_iter"), py::arg("plane_stress_tol"), py::arg("plane_stress_max_iter"),
             "Constants that are the same for all points: nd (2 for intrinsic 2-D, 3 otherwise), the failure "
             "type, the creep exponent, f_s, kappa, GcII/Gc, DP_phi (degrees), DP_q, plane stress (nd = 3), the "
             "creep-only table ((log10 c of its first value, step), s_v, ds_v) and the tolerances.")
        .def("__call__", &ReducedCVEKernelRunner::call,
             py::arg("strains").noconvert(), py::arg("dt"), py::arg("dam"), py::arg("lame"), py::arg("shear"),
             py::arg("bulk"), py::arg("viscosity"), py::arg("f_t"), py::arg("stress").noconvert(),
             py::arg("eta_c").noconvert(), py::arg("strain_v").noconvert(), py::arg("ep_old"),
             py::arg("dsigma_dstrain").noconvert(), py::arg("E_elastic").noconvert(),
             py::arg("E_psi").noconvert(), py::arg("lambda_v_field").noconvert(),
             py::arg("lambda_c_field").noconvert(),
             "Update all points in place (flat arrays: 6 values per point for strains, stress, eta_c, strain_v "
             "and ep_old, 36 for dsigma_dstrain, 2 for lambda_c_field). lame, shear, bulk, viscosity and f_t "
             "hold one value, or one value per point. With plane stress, strains[2] is overwritten with e_zz. "
             "Arrays written in place must be C-contiguous float64. Returns a boolean array of the points at "
             "which the reduced Newton method did not converge; their outputs are left unchanged.");

    m.def("condense_zz", &cohesive_viscoelastic::reduced::condense_zz_tangents, py::arg("tangents").noconvert(),
          "Plane-stress condensation of the tangents (36 values per point, C-contiguous float64) in place: "
          "C - C[:, zz] C[zz, :] / C[zz, zz], with zero zz row and column.");
}
