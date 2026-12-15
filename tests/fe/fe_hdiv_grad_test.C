// libmesh includes
#include "libmesh/elem.h"
#include "libmesh/fe.h"
#include "libmesh/fe_interface.h"
#include "libmesh/fe_map.h"
#include "libmesh/mesh.h"
#include "libmesh/mesh_generation.h"
#include "libmesh/node.h"
#include "libmesh/quadrature_gauss.h"
#include "libmesh/tensor_value.h"

// unit test includes
#include "test_comm.h"

#include "libmesh_cppunit.h"

using namespace libMesh;

/**
 * Verifies HDivFETransformation::map_dphi (the physical-space gradients of
 * H(div)-conforming Raviart-Thomas shape functions) by comparing
 * fe->get_dphi() against a central-difference approximation built from
 * map_phi's own output (fe->get_phi()), evaluated at physical points
 * perturbed via FEMap::inverse_map.
 */
class HDivGradTest : public CppUnit::TestCase
{
public:
  LIBMESH_CPPUNIT_TEST_SUITE(HDivGradTest);

#if LIBMESH_DIM > 1
  CPPUNIT_TEST(testQuad8Affine);
  CPPUNIT_TEST(testTri6Affine);
#if LIBMESH_ENABLE_SECOND_DERIVATIVES
  CPPUNIT_TEST(testQuad8NonAffine);
  CPPUNIT_TEST(testTri6NonAffine);
#endif
#endif
#if LIBMESH_DIM > 2
  CPPUNIT_TEST(testHex27Affine);
  CPPUNIT_TEST(testTet14Affine);
#if LIBMESH_ENABLE_SECOND_DERIVATIVES
  CPPUNIT_TEST(testHex27NonAffine);
  CPPUNIT_TEST(testTet14NonAffine);
#endif
#endif

  CPPUNIT_TEST_SUITE_END();

public:
  void setUp() {}
  void tearDown() {}

#if LIBMESH_DIM > 1
  // RAVIART_THOMAS dof placement piggybacks on the second-order edge/face
  // nodes, so the geometric element types must be the second-order ones
  // (QUAD8, TRI6, ...) even though the RT approximation order used here
  // is FIRST.
  void testQuad8Affine() { testGradByFiniteDifference(QUAD8, false); }
  void testQuad8NonAffine() { testGradByFiniteDifference(QUAD8, true); }
  void testTri6Affine() { testGradByFiniteDifference(TRI6, false); }
  void testTri6NonAffine() { testGradByFiniteDifference(TRI6, true); }
#endif

#if LIBMESH_DIM > 2
  void testHex27Affine() { testGradByFiniteDifference(HEX27, false); }
  void testHex27NonAffine() { testGradByFiniteDifference(HEX27, true); }
  void testTet14Affine() { testGradByFiniteDifference(TET14, false); }
  void testTet14NonAffine() { testGradByFiniteDifference(TET14, true); }
#endif

private:
  // Builds a single-element mesh of the given type, optionally distorting
  // one node so the element's map is non-affine, then checks the HDiv
  // shape function gradients returned by fe->get_dphi() at every
  // quadrature point and coordinate direction.
  void testGradByFiniteDifference(const ElemType elem_type, const bool distort)
  {
    LOG_UNIT_TEST;

    Mesh mesh(*TestCommWorld);
    unsigned int dim = 0;

    switch (elem_type)
      {
      case QUAD8:
      case TRI6:
        dim = 2;
        MeshTools::Generation::build_square
          (mesh, 1, 1, 0., 1., 0., 1., elem_type);
        break;
      case HEX27:
      case TET14:
        dim = 3;
        MeshTools::Generation::build_cube
          (mesh, 1, 1, 1, 0., 1., 0., 1., 0., 1., elem_type);
        break;
      default:
        libmesh_error_msg("Unsupported element type " << elem_type);
      }

    auto elem_range = mesh.active_local_element_ptr_range();
    if (elem_range.begin() == elem_range.end())
      return;
    const Elem * elem = *(elem_range.begin());

    if (distort)
      {
        // Move one of this element's own vertices partway toward the
        // element's own vertex average, without touching the associated
        // edge/face nodes -- this turns the element's boundary curved and
        // gives the map nonzero second derivatives, exercising the terms
        // in map_dphi (A and B in the derivation) that vanish identically
        // on an affine element. For a straight-sided simplex, the signed
        // volume is an affine function of any single vertex's position,
        // and moving that vertex to the vertex average reduces the signed
        // volume to a positive fraction (1/n_vertices) of the original;
        // moving only partway there is therefore guaranteed to keep the
        // element non-degenerate, regardless of the element's own size or
        // shape, unlike a fixed or size-scaled absolute displacement.
        Node & node = mesh.node_ref(elem->node_id(0));
        const Point target = elem->vertex_average();
        for (auto d : make_range(dim))
          node(d) += Real(0.3) * (target(d) - node(d));
      }

    const FEType fe_type(FIRST, RAVIART_THOMAS);
    std::unique_ptr<FEVectorBase> fe(FEVectorBase::build(dim, fe_type));

    const std::vector<std::vector<RealTensor>> & dphi = fe->get_dphi();
    const std::vector<std::vector<RealGradient>> & phi = fe->get_phi();
    const std::vector<Point> & xyz = fe->get_xyz();

    QGauss qrule(dim, fe_type.default_quadrature_order());
    fe->attach_quadrature_rule(&qrule);

    fe->reinit(elem);

    // Copy out what we need before the perturbed reinit() calls below
    // overwrite fe's internal state.
    const std::vector<std::vector<RealTensor>> dphi_base = dphi;
    const std::vector<Point> qpoints = xyz;

    const Real h = 1e-6;
    const Real tol = 5e-4;

    for (auto qp : index_range(qpoints))
      {
        const Point x0 = qpoints[qp];

        for (auto l : make_range(dim))
          {
            Point x_plus = x0;
            x_plus(l) += h;
            Point x_minus = x0;
            x_minus(l) -= h;

            std::vector<Point> pts_plus
              (1, FEMap::inverse_map(dim, elem, x_plus));
            fe->reinit(elem, &pts_plus);
            const std::vector<std::vector<RealGradient>> phi_plus = phi;

            std::vector<Point> pts_minus
              (1, FEMap::inverse_map(dim, elem, x_minus));
            fe->reinit(elem, &pts_minus);
            const std::vector<std::vector<RealGradient>> phi_minus = phi;

            for (auto i : index_range(dphi_base))
              for (auto k : make_range(LIBMESH_DIM))
                {
                  const Real fd =
                    (phi_plus[i][0](k) - phi_minus[i][0](k)) / (2*h);

                  LIBMESH_ASSERT_FP_EQUAL(fd, dphi_base[i][qp](k, l), tol);
                }
          }
      }
  }
};

CPPUNIT_TEST_SUITE_REGISTRATION(HDivGradTest);


/**
 * Checks the reference element second derivatives of NEDELEC_ONE, which
 * RAVIART_THOMAS also uses in 2D, against central differences of the
 * first derivatives.
 */
class VectorSecondDerivTest : public CppUnit::TestCase
{
public:
  LIBMESH_CPPUNIT_TEST_SUITE(VectorSecondDerivTest);

#ifdef LIBMESH_ENABLE_SECOND_DERIVATIVES
#if LIBMESH_DIM > 1
  CPPUNIT_TEST(testNedelecQuad9Second);
#endif
#if LIBMESH_DIM > 2
  CPPUNIT_TEST(testNedelecHex27First);
#endif
#endif

  CPPUNIT_TEST_SUITE_END();

#ifdef LIBMESH_ENABLE_SECOND_DERIVATIVES
public:
  // Generic interior points, so that no term vanishes by symmetry
  void testNedelecQuad9Second() { testReference<2>(QUAD9, SECOND, Point(0.3, -0.45)); }
  void testNedelecHex27First() { testReference<3>(HEX27, FIRST, Point(0.3, -0.45, 0.6)); }

private:
  template <unsigned int Dim>
  void testReference(const ElemType elem_type, const Order order, const Point & p)
  {
    LOG_UNIT_TEST;

    auto elem = Elem::build(elem_type);
    std::vector<std::unique_ptr<Node>> nodes;
    for (const auto n : make_range(elem->n_nodes()))
      {
        nodes.push_back(Node::build(elem->master_point(n), n));
        elem->set_node(n, nodes.back().get());
      }

    const unsigned int n_dofs =
      FEInterface::n_shape_functions(FEType(order, NEDELEC_ONE), elem.get());
    // The first derivatives are at most quadratic in each reference
    // coordinate, so central differences are exact and a large step
    // limits roundoff
    const Real h = 0.1;

    // Components of each second derivative: xx, xy, yy, xz, yz, zz
    const unsigned int first[] = {0,0,1,0,1,2}, second[] = {0,1,1,2,2,2};

    for (const auto i : make_range(n_dofs))
      for (const auto k : make_range(Dim == 2 ? 3 : 6))
        {
          Point pp = p, pm = p;
          pp(second[k]) += h;
          pm(second[k]) -= h;

          const RealGradient difference =
            (FE<Dim,NEDELEC_ONE>::shape_deriv(elem.get(), order, i, first[k], pp, false) -
             FE<Dim,NEDELEC_ONE>::shape_deriv(elem.get(), order, i, first[k], pm, false)) / (2*h);

          const RealGradient derivative =
            FE<Dim,NEDELEC_ONE>::shape_second_deriv(elem.get(), order, i, k, p, false);

          for (const auto d : make_range(LIBMESH_DIM))
            LIBMESH_ASSERT_FP_EQUAL(difference(d), derivative(d), TOLERANCE);
        }
  }
#endif
};

CPPUNIT_TEST_SUITE_REGISTRATION(VectorSecondDerivTest);
