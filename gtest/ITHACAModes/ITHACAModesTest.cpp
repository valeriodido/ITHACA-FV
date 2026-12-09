// Test file relative to the Modes class
#include "fvCFD.H"
#include "Modes.H"
#include "ITHACAPOD.H"
#include "ITHACAutilities.H"
#include "processorFvPatch.H"
#include "fixedGradientFvPatchFields.H"
#include "mixedFvPatchFields.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "../OpenFOAMTest.hpp"
#include <gtest/gtest.h>
#include <type_traits>

/*
The objective here is to generate some fields, not necessary to solve a physical problem.

Vol fields (p, p_rgh, T, U): the snapshots keep the boundary condition types read from 0/, with non-uniform
values on every patch, so that the POD computation (and reconstruction) checks the correct treatment of the
boundary conditions. Between them the fields cover zeroGradient (p), fixedFluxPressure (p_rgh),
fixedGradient (T), mixed (T, U) and fixedValue (U) patches.

Surface fields (phi): the faces on processor patches are internal faces of the undecomposed mesh, so the
reconstruction has to assign them from the modes. Old versions of ITHACA did not do it. This is only testable
in a decomposed case.
*/

namespace
{

constexpr label nSnapshots = 20;
constexpr label nPODmodes = 4; // The snapshots can be exactly represented by 4 modes
constexpr scalar tolerance = 1e-10;

class Case
{
public:
    Case(int argc, char* argv[])
    {
        argList::noBanner(); // Little trick to avoid printing the OpenFOAM banner in the test output
        _args = autoPtr<argList>(new argList(argc, argv, true, true, false));
        if (!_args->checkRootCase())
        {
            Foam::FatalError.exit();
        }
        _runTime = autoPtr<Time>(new Time(Time::controlDictName, _args()));
        _mesh = autoPtr<fvMesh>(
            new fvMesh(
                IOobject(
                    fvMesh::defaultRegion,
                    _runTime->timeName(),
                    _runTime->time(),
                    IOobject::MUST_READ)));
        ITHACAparameters::getInstance(*_mesh, *_runTime);
    }

    Time& runTime() { return *_runTime; }
    fvMesh& mesh() { return *_mesh; }

private:
    autoPtr<argList> _args;
    autoPtr<Time> _runTime;
    autoPtr<fvMesh> _mesh;
};

std::unique_ptr<Case> foamCase;

template <class F>
constexpr bool isVol = std::is_same_v<F, volScalarField> || std::is_same_v<F, volVectorField>;
template <class F>
constexpr bool isSurface = std::is_same_v<F, surfaceScalarField>;

// Modes type matching a field type
template <class F>
struct ModesOf;
template <class Type, template <class> class PatchField, class GeoMesh>
struct ModesOf<GeometricField<Type, PatchField, GeoMesh>> {
    using type = Modes<Type, PatchField, GeoMesh>;
};

// Type of the values of a field (scalar or vector)
template <class F>
struct ValueOf;
template <class Type, template <class> class PatchField, class GeoMesh>
struct ValueOf<GeometricField<Type, PatchField, GeoMesh>> {
    using type = Type;
};

// Fields used by the typed tests: the field type and the name of the file in 0/ to read it from.
// A tag per field (and not only per type) lets several fields of the same type, with different boundary
// conditions, run through the same tests.
template <class F, const char* Name>
struct FieldTag
{
    using type = F;
    static word name() { return Name; }
};
inline constexpr char pName[] = "p";
inline constexpr char prghName[] = "p_rgh";
inline constexpr char TName[] = "T";
inline constexpr char UName[] = "U";
inline constexpr char phiName[] = "phi";

// Value of a field of type Type built from the scalar s: a vector has two different non-zero components
template <class Type>
Type toValue(const scalar s)
{
    if constexpr (std::is_same_v<Type, vector>)
    {
        return vector(s, -0.5 * s, 0.0);
    } else
    {
        return s;
    }
}


// Field with the boundary conditions defined in 0/<fieldName> and zero internal values
template <class F>
F readTemplate(fvMesh& mesh, const word& fieldName)
{
    F field(IOobject(fieldName, "0", mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
    field.primitiveFieldRef() = Zero;
    return field;
}

void requireFixedFluxPressure(const volScalarField& field)
{
    bool found = false;
    forAll(field.boundaryField(), patchI)
    {
        found = found || isA<fixedFluxPressureFvPatchScalarField>(field.boundaryField()[patchI]);
    }
    if (!found)
    {
        FatalErrorInFunction << "The test case must have at least one fixedFluxPressure boundary condition" << exit(FatalError);
    }
}

// Value of the i-th snapshot at the position c: a combination of 4 spatial/temporal modes
scalar snapshotValue(const vector& c, const label i)
{
    constexpr label K = 4;
    constexpr scalar phases[K] = { 0.5, 1.0, 1.5, 2.0 };
    constexpr scalar amplitudes[K] = { 1.0, 0.6, 0.3, 0.15 };
    const scalar pi = constant::mathematical::pi;

    scalar value = 0.0;
    for (label k = 0; k < K; k++)
    {
        const scalar spatialMode = 2.0 * Foam::sin(phases[k] * pi * c.x()) * Foam::sin(phases[k] * pi * c.y());
        const scalar temporalMode = Foam::sqrt(2.0) * Foam::cos(2.0 * pi * scalar(k + 1) * i / scalar(nSnapshots));
        value += amplitudes[k] * spatialMode * temporalMode;
    }
    return value;
}

// Sets the values of a surface field on every patch from the same function as the internal faces.
void setSurfaceBoundaryValues(surfaceScalarField& field, const label i)
{
    const fvMesh& mesh = field.mesh();
    forAll(field.boundaryFieldRef(), patchI)
    {
        fvsPatchScalarField& patchField = field.boundaryFieldRef()[patchI];
        const vectorField& faceCentres = mesh.Cf().boundaryField()[patchI];
        scalar sign = 1.0;

        if (isA<refCast<processorFvPatchScalarField>>(patchField))
        {
            // On decomposed meshes, OpenFOAM keeps the original orientation on the lower rank
            sign = (procPatch->myProcNo() < procPatch->neighbProcNo()) ? 1.0 : -1.0;
        }
        forAll(patchField, faceI)
        {
            patchField[faceI] = sign * snapshotValue(faceCentres[faceI], i);
        }
    }
}

// Sets the values of a vol field on every patch from the same function as the internal field, as a solver
// would leave them: each snapshot is a valid field whatever the type of its boundary conditions.
// - zeroGradient patches take the values of the neighbouring cells
// - processor patches take the values of the cells on the other rank (mesh.C() holds their centres there)
// - the other patches take the function at the face centres, with consistent patch data: the gradient of
//   fixedGradient patches (fixedFluxPressure included), refValue and refGrad of mixed ones
template <class Type>
void setVolBoundaryValues(GeometricField<Type, fvPatchField, volMesh>& field, const label i)
{
    const fvMesh& mesh = field.mesh();
    forAll(field.boundaryFieldRef(), patchI)
    {
        fvPatchField<Type>& pf = field.boundaryFieldRef()[patchI];
        if (isA<emptyFvPatchField<Type>>(pf))
        {
            continue;
        }

        const Field<Type> internal(pf.patchInternalField());
        if (isA<zeroGradientFvPatchField<Type>>(pf))
        {
            pf == internal;
            continue;
        }

        const vectorField& centres = pf.coupled()
            ? static_cast<const vectorField&>(mesh.C().boundaryField()[patchI])
            : static_cast<const vectorField&>(mesh.Cf().boundaryField()[patchI]);
        Field<Type> values(centres.size());
        forAll(centres, faceI)
        {
            values[faceI] = toValue<Type>(snapshotValue(centres[faceI], i));
        }
        pf == values;

        const Field<Type> grad((values - internal) * pf.patch().deltaCoeffs());
        if (isA<fixedGradientFvPatchField<Type>>(pf))
        {
            refCast<fixedGradientFvPatchField<Type>>(pf).gradient() = grad;
        }
        else if (isA<mixedFvPatchField<Type>>(pf))
        {
            refCast<mixedFvPatchField<Type>>(pf).refValue() = values;
            refCast<mixedFvPatchField<Type>>(pf).refGrad() = grad;
        }
    }
}

// nSnapshots snapshots of a vol (scalar or vector) or surface scalar field, evaluated at the cell or face centres.
// They also get their values on every patch (processor ones included), see setSurfaceBoundaryValues and setVolBoundaryValues.
template <class F>
PtrList<F> makeSnapshots(Case& c, const word& fieldName, const bool checkBC = true)
{
    static_assert(isVol<F> || isSurface<F>, "Only vol scalar/vector and surface scalar fields are supported");
    using Type = typename ValueOf<F>::type;
    fvMesh& mesh = c.mesh();

    F boundaryTemplate = readTemplate<F>(mesh, fieldName);
    if constexpr (std::is_same_v<F, volScalarField>)
    {
        if (checkBC)
        {
            requireFixedFluxPressure(boundaryTemplate);
        }
    }

    // Where the internal field is evaluated: cell centres for vol fields, internal face centres for surface fields
    const vectorField& centres = isVol<F> ? mesh.C().primitiveField() : mesh.Cf().primitiveField();

    PtrList<F> snapshots(nSnapshots);
    c.runTime().setTime(0, 0);
    for (label i = 0; i < nSnapshots; i++)
    {
        c.runTime()++;
        snapshots.set(
            i,
            new F(
                IOobject(fieldName, c.runTime().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
                boundaryTemplate));

        forAll(centres, j)
        {
            snapshots[i].primitiveFieldRef()[j] = toValue<Type>(snapshotValue(centres[j], i));
        }
        if constexpr (isSurface<F>)
        {
            setSurfaceBoundaryValues(snapshots[i], i);
        }
        else
        {
            setVolBoundaryValues(snapshots[i], i);
        }
    }
    return snapshots;
}

volScalarModes computePOD(PtrList<volScalarField>& snapshots, const word& fieldName, const bool correctBC)
{
    volScalarModes modes;
    ITHACAPOD::getModes(snapshots, modes, fieldName, false, 0, 0, nPODmodes, correctBC);
    return modes;
}

// Reconstructs one field per column of coeffs, starting from a zeroed copy of the field read from 0/
template <class F>
PtrList<F> reconstructAll(
    Case& c, typename ModesOf<F>::type& modes, const Eigen::MatrixXd& coeffs,
    const word& fieldName, const bool treatBC)
{
    F inputTemplate = readTemplate<F>(c.mesh(), fieldName);

    PtrList<F> reconstructed(coeffs.cols());
    for (label i = 0; i < coeffs.cols(); i++)
    {
        reconstructed.set(
            i,
            modes.reconstruct(inputTemplate, coeffs.col(i), "reconstructed" + fieldName, treatBC).clone());
    }
    return reconstructed;
}

// Uses the snapshots themselves as modes, with the unit vectors as coefficients: the reconstruction has to give
// back the snapshots (ITHACAPOD::getModes weighs them with the cell volumes, which is not meaningful for them)
template <class F>
PtrList<F> reproduceSnapshots(Case& c, PtrList<F>& snapshots, const word& fieldName, const bool treatBC)
{
    typename ModesOf<F>::type modes;
    modes.resize(snapshots.size());
    forAll(snapshots, i)
    {
        modes.set(i, snapshots[i].clone());
    }
    return reconstructAll<F>(c, modes, Eigen::MatrixXd::Identity(snapshots.size(), snapshots.size()), fieldName, treatBC);
}

// Parts of a field compared by relativeError
enum class Compare
{
    All,                  // internal field and every patch
    AllButMixed,          // internal field and every patch, except the mixed ones
    ProcessorPatchesOnly  // only the processor patches
};

// Worst relative L2 error over the snapshots, on the parts of the field selected by what. The sums are reduced
// exactly once per snapshot, so that all the ranks do the same number of collective calls whatever their number
// of processor patches.
template <class F>
scalar relativeError(PtrList<F>& reference, PtrList<F>& approximation, const Compare what = Compare::All)
{
    using Type = typename ValueOf<F>::type;
    scalar worst = 0.0;
    for (label i = 0; i < reference.size(); i++)
    {
        scalar diff2 = 0.0, ref2 = 0.0;
        auto accumulate = [&](const Field<Type>& ref, const Field<Type>& approx) {
            diff2 += sum(magSqr(ref - approx));
            ref2 += sum(magSqr(ref));
        };

        if (what != Compare::ProcessorPatchesOnly)
        {
            accumulate(reference[i].primitiveField(), approximation[i].primitiveField());
        }
        forAll(reference[i].boundaryField(), patchI)
        {
            const auto& refPatch = reference[i].boundaryField()[patchI];
            bool include = true;
            if (what == Compare::ProcessorPatchesOnly)
            {
                include = isA<processorFvPatch>(refPatch.patch());
            }
            else if constexpr (isVol<F>)
            {
                include = (what == Compare::All) || !isA<mixedFvPatchField<Type>>(refPatch);
            }
            if (include)
            {
                accumulate(refPatch, approximation[i].boundaryField()[patchI]);
            }
        }
        reduce(diff2, sumOp<scalar>());
        reduce(ref2, sumOp<scalar>());
        worst = max(worst, Foam::sqrt(diff2 / max(ref2, VSMALL)));
    }
    return worst;
}

// Checks that the patch data of the reconstructed fields agree with their values, on the patches whose
// values reconstruction sets from the modes: the gradient of fixedGradient patches (fixedFluxPressure
// included) is the one implied by the values, the refValue of mixed patches is the value itself. The mixed
// check only holds before the boundary conditions are evaluated, which changes the value of a mixed patch.
// Returns how many patches of each kind were checked, so the caller can make sure some were.
template <class Type>
std::pair<label, label> checkPatchData(PtrList<GeometricField<Type, fvPatchField, volMesh>>& fields, const bool evaluated)
{
    label nGradient = 0, nMixed = 0;
    forAll(fields, i)
    {
        forAll(fields[i].boundaryField(), patchI)
        {
            const fvPatchField<Type>& pf = fields[i].boundaryField()[patchI];
            SCOPED_TRACE("patch " + pf.patch().name() + ", field " + Foam::name(i));
            if (isA<fixedGradientFvPatchField<Type>>(pf))
            {
                nGradient++;
                const Field<Type> impliedGrad((pf - pf.patchInternalField()) * pf.patch().deltaCoeffs());
                const Field<Type>& grad = refCast<const fixedGradientFvPatchField<Type>>(pf).gradient();
                EXPECT_LT(max(mag(grad - impliedGrad)), tolerance * max(scalar(1), max(mag(impliedGrad))));
            }
            else if (isA<mixedFvPatchField<Type>>(pf) && !evaluated)
            {
                nMixed++;
                const Field<Type>& refValue = refCast<const mixedFvPatchField<Type>>(pf).refValue();
                EXPECT_LT(max(mag(refValue - pf)), tolerance);
            }
        }
    }
    return { returnReduce(nGradient, sumOp<label>()), returnReduce(nMixed, sumOp<label>()) };
}

// Total number of faces on processor patches (0 in a serial run)
label nProcessorFaces(const fvMesh& mesh)
{
    label n = 0;
    for (const fvPatch& patch : mesh.boundary())
    {
        if (isA<processorFvPatch>(patch))
        {
            n += patch.size();
        }
    }
    reduce(n, sumOp<label>());
    return n;
}

class ModesTest : public testing::Test
{
protected:
    void SetUp() override
    {
        Foam::FatalError.throwExceptions(); // So we don't stop the test on a fatal error
    }

    void TearDown() override
    {
        Foam::FatalError.dontThrowExceptions();
        // In parallel runs all the ranks write in the same folder: wait for them before removing it
        if (Pstream::parRun())
        {
            UPstream::barrier(UPstream::worldComm);
        }
        if (Pstream::master())
        {
            system("rm -r ./ITHACAoutput");
        }
    }

    Case& testCase() { return *foamCase; }
};

} // namespace


TEST_F(ModesTest, PODGivesTheRequestedNumberOfModes)
{
    PtrList<volScalarField> prgh = makeSnapshots<volScalarField>(testCase(), "p_rgh");
    PtrList<volScalarField> p = makeSnapshots<volScalarField>(testCase(), "p", false);

    ASSERT_EQ(computePOD(prgh, "p_rgh", false).size(), nPODmodes);
    ASSERT_EQ(computePOD(p, "p", true).size(), nPODmodes);
}

TEST_F(ModesTest, CoefficientsHaveOneColumnPerSnapshot)
{
    PtrList<volScalarField> prgh = makeSnapshots<volScalarField>(testCase(), "p_rgh");
    volScalarModes modes = computePOD(prgh, "p_rgh", false);

    Eigen::MatrixXd coeffs = ITHACAutilities::getCoeffs(prgh, modes, nPODmodes);
    ASSERT_EQ(coeffs.rows(), nPODmodes);
    ASSERT_EQ(coeffs.cols(), nSnapshots);
}

// Here we check that fixedFluxPressure boundary conditions do not fail if BC correction is requested.
TEST_F(ModesTest, TreatingBCWorksForFixedFluxPressure)
{
    PtrList<volScalarField> prgh = makeSnapshots<volScalarField>(testCase(), "p_rgh");
    volScalarModes modes = computePOD(prgh, "p_rgh", true);
    Eigen::MatrixXd coeffs = ITHACAutilities::getCoeffs(prgh, modes, nPODmodes);

    PtrList<volScalarField> reconstructed = reconstructAll<volScalarField>(testCase(), modes, coeffs, "p_rgh", true);
    EXPECT_LT(ITHACAutilities::errorL2Rel(prgh, reconstructed).norm(), tolerance);

    forAll(reconstructed, i)
    {
        forAll(reconstructed[i].boundaryField(), patchi)
        {
            const auto& pf = reconstructed[i].boundaryField()[patchi];
            if (isA<fixedFluxPressureFvPatchScalarField>(pf))
            {
                const scalarField& ref = prgh[i].boundaryField()[patchi];
                EXPECT_LT(max(mag(pf - ref)), tolerance);
                const scalarField impliedGrad = (pf - pf.patchInternalField()) * pf.patch().deltaCoeffs();
                EXPECT_LT(max(mag(refCast<const fixedFluxPressureFvPatchScalarField>(pf).gradient() - impliedGrad)),
                    tolerance);
            }
        }
    }
}

TEST_F(ModesTest, ReconstructionIsExactWithBC)
{
    PtrList<volScalarField> p = makeSnapshots<volScalarField>(testCase(), "p", false);
    volScalarModes modes = computePOD(p, "p", true);
    Eigen::MatrixXd coeffs = ITHACAutilities::getCoeffs(p, modes, nPODmodes);

    PtrList<volScalarField> reconstructed = reconstructAll<volScalarField>(testCase(), modes, coeffs, "p", true);
    EXPECT_LT(ITHACAutilities::errorL2Rel(p, reconstructed).norm(), tolerance);
}

TEST_F(ModesTest, ReconstructionIsExactWithoutBC)
{
    PtrList<volScalarField> prgh = makeSnapshots<volScalarField>(testCase(), "p_rgh");
    volScalarModes modes = computePOD(prgh, "p_rgh", false);
    Eigen::MatrixXd coeffs = ITHACAutilities::getCoeffs(prgh, modes, nPODmodes);

    PtrList<volScalarField> reconstructed = reconstructAll<volScalarField>(testCase(), modes, coeffs, "p_rgh", false);
    EXPECT_LT(ITHACAutilities::errorL2Rel(prgh, reconstructed).norm(), tolerance);
}

// Same as TreatingBCWorksForFixedFluxPressure, for plain fixedGradient (walls) and mixed (lid) patches.
// The fixedGradient patches must give back the snapshots, with consistent gradients. The mixed patches are not
// compared: evaluating them mixes refValue with the refGrad of the field read from 0/, which the modes do not
// carry, so their values are not expected to match the snapshots after the BC treatment.
TEST_F(ModesTest, TreatingBCWorksForFixedGradientAndMixed)
{
    PtrList<volScalarField> T = makeSnapshots<volScalarField>(testCase(), "T", false);
    volScalarModes modes = computePOD(T, "T", true);
    Eigen::MatrixXd coeffs = ITHACAutilities::getCoeffs(T, modes, nPODmodes);

    PtrList<volScalarField> reconstructed = reconstructAll<volScalarField>(testCase(), modes, coeffs, "T", true);
    EXPECT_LT(ITHACAutilities::errorL2Rel(T, reconstructed).norm(), tolerance);
    EXPECT_LT(relativeError(T, reconstructed, Compare::AllButMixed), tolerance);
    EXPECT_GT(checkPatchData(reconstructed, true).first, 0) << "No fixedGradient patch was checked";
}

// Trick to run the same test for every field: TypeParam is a FieldTag, with the field type and its name
template <class Tag>
class RoundTripTest : public ModesTest
{
};

typedef testing::Types<
    FieldTag<volScalarField, pName>,    // zeroGradient
    FieldTag<volScalarField, prghName>, // fixedFluxPressure
    FieldTag<volScalarField, TName>,    // fixedGradient and mixed
    FieldTag<volVectorField, UName>,    // fixedValue and mixed
    FieldTag<surfaceScalarField, phiName>>
    FieldTags;
TYPED_TEST_SUITE(RoundTripTest, FieldTags);

TYPED_TEST(RoundTripTest, ReconstructionAssignsEveryPatch)
{
    using F = typename TypeParam::type;
    const word fieldName = TypeParam::name();
    SCOPED_TRACE("field " + fieldName);
    if (Pstream::parRun())
    {
        ASSERT_GT(nProcessorFaces(this->testCase().mesh()), 0) << "The decomposed mesh has no processor faces";
    }

    PtrList<F> snapshots = makeSnapshots<F>(this->testCase(), fieldName, false);
    std::vector<bool> treatBCOptions = { false };
    if constexpr (isVol<F>)
    {
        treatBCOptions.push_back(true);
    }

    for (const bool treatBC : treatBCOptions)
    {
        SCOPED_TRACE(treatBC ? "with BC treatment" : "without BC treatment");
        PtrList<F> reconstructed = reproduceSnapshots(this->testCase(), snapshots, fieldName, treatBC);

        // Every patch is assigned from the modes. Evaluating the BCs then gives back the same values, except on
        // mixed patches (see TreatingBCWorksForFixedGradientAndMixed), which are only compared without it.
        EXPECT_LT(relativeError(snapshots, reconstructed, treatBC ? Compare::AllButMixed : Compare::All), tolerance)
            << "Reconstruction error on the whole field is too high";
        EXPECT_LT(relativeError(snapshots, reconstructed, Compare::ProcessorPatchesOnly), tolerance)
            << "Reconstruction error on the processor patches is too high";

        if constexpr (isVol<F>)
        {
            checkPatchData(reconstructed, treatBC);
        }
    }
}

int main(int argc, char** argv)
{
    OpenFOAMTest::setArguments(argc, argv);
    testing::InitGoogleTest(&argc, argv);

    foamCase = std::make_unique<Case>(argc, argv);
    const int result = RUN_ALL_TESTS();
    foamCase.reset(); // Finalizes MPI in a parallel run, after all the tests

    return result;
}
