#include "fvCFD.H"
#include "ITHACAassign.H"
#include "Foam2Eigen.H"
#include "../OpenFOAMTest.hpp"
#include <gtest/gtest.h>
#include <type_traits>

/*
This test suite checks correct functioning of the ITHACAassign utility suite.
The functions tested here for the moment are:
assignPatchValue, assignBCValue and assignBCGradient.
The boundary conditions in 0/T and 0/U cover the patch types these functions
treat differently: fixedValue, calculated, zeroGradient, fixedGradient, mixed
and (T only) fixedFluxPressure.
*/

namespace
{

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

// Field with the boundary conditions defined in 0/<fieldName> and zero internal values
template <class Type>
Type readTemplate(fvMesh& mesh, const word& fieldName)
{
    Type field(IOobject(fieldName, "0", mesh, IOobject::MUST_READ, IOobject::NO_WRITE), mesh);
    field.primitiveFieldRef() = Zero;
    return field;
}

template <class Type>
Type linearCombination(const vector& c, const scalar a = 1.0, const vector& b = vector(1, 2, -3))
{
    const scalar s_value = a + Foam::dot(b, c);
    Type value = Zero;
    for (direction d = 0; d < pTraits<Type>::nComponents; d++)
    {
        setComponent(value, d) = (d + 1) * s_value;
    }
    return value;
}

// Fill the internal field of a vol field with a non-uniform value for testing purposes
// We use a linear function y = a + x * b so derivatives are easy to check
template <class Type>
void fillInternalField(GeometricField<Type, fvPatchField, volMesh>& field)
{
    const scalar a_coeff = 1.0;
    const vector linearCoefficients = vector(1, 2, -3);
    forAll(field.internalField(), cellI)
    {
        const vector& c = field.mesh().C()[cellI];
        field.internalFieldRef()[cellI] = linearCombination<Type>(c, a_coeff, linearCoefficients);
    }
}

// Exact normal gradient of linearCombination on a patch with outward normal n
template <class Type>
Type exactGradient(const vector& n, const vector& b = vector(1, 2, -3))
{
    const scalar s_value = Foam::dot(b, n);
    Type value = Zero;
    for (direction d = 0; d < pTraits<Type>::nComponents; d++)
    {
        setComponent(value, d) = (d + 1) * s_value;
    }
    return value;
}

template <class Type>
void comparePatch(const Field<Type>& actual, const Field<Type>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_LE(max(mag(actual - expected)), tolerance);
}

template <class Type>
void isSamePatch(const fvPatchField<Type>& actual, const fvPatchField<Type>& expected)
{
    // Compares the entire patch, depending on the type (value+gradient+refValue)
    comparePatch<Type>(actual, expected);
    if (isA<fixedGradientFvPatchField<Type>>(actual))
    {
        comparePatch<Type>(refCast<const fixedGradientFvPatchField<Type>>(actual).gradient(),
                           refCast<const fixedGradientFvPatchField<Type>>(expected).gradient());
    }
    else if (isA<mixedFvPatchField<Type>>(actual))
    {
        comparePatch<Type>(refCast<const mixedFvPatchField<Type>>(actual).refValue(),
                           refCast<const mixedFvPatchField<Type>>(expected).refValue());
        comparePatch<Type>(refCast<const mixedFvPatchField<Type>>(actual).refGrad(),
                           refCast<const mixedFvPatchField<Type>>(expected).refGrad());
    }
}

// Field function evaluated at the face centres of a given patch
template <class Type>
Field<Type> patchValues(const fvMesh& mesh, const label patchI)
{
    const vectorField& faceCentres = mesh.Cf().boundaryField()[patchI];
    Field<Type> values(faceCentres.size());
    forAll(faceCentres, faceI)
    {
        values[faceI] = linearCombination<Type>(faceCentres[faceI]);
    }
    return values;
}

// Assign non-uniform values with assignBCValue to every non-coupled patch, checking that:
// - fixedValue and calculated patches take the values
// - mixed patches take the values, and the same as refValue, leaving refGrad and valueFraction unchanged
// - zeroGradient patches are skipped
// - fixedGradient (and derived) patches are rejected with an error, and left unchanged
template <class Type>
void checkAssignBCValue(GeometricField<Type, fvPatchField, volMesh>& field)
{
    const fvMesh& mesh = field.mesh();
    label nFixedValue = 0;
    label nMixed = 0;
    label nSkipped = 0;
    label nRejected = 0;

    fillInternalField(field);

    forAll(field.boundaryField(), patchI)
    {
        const fvPatchField<Type>& pf = field.boundaryField()[patchI];
        if (pf.coupled())
        {
            continue;
        }
        SCOPED_TRACE(field.name() + " on " + mesh.boundary()[patchI].name());
        const Field<Type> values(patchValues<Type>(mesh, patchI));
        const Field<Type> before(pf);

        if (isA<fixedGradientFvPatchField<Type>>(pf))
        {
            nRejected++;
            EXPECT_THROW(ITHACAutilities::assignBCValue(field, patchI, values), Foam::error);
            comparePatch<Type>(pf, before);
        }
        else if (isA<zeroGradientFvPatchField<Type>>(pf))
        {
            nSkipped++;
            ITHACAutilities::assignBCValue(field, patchI, values);
            comparePatch<Type>(pf, before);
        }
        else if (isA<mixedFvPatchField<Type>>(pf))
        {
            nMixed++;
            const auto& mixed = refCast<const mixedFvPatchField<Type>>(pf);
            const Field<Type> refGrad(mixed.refGrad());
            const scalarField valueFraction(mixed.valueFraction());

            ITHACAutilities::assignBCValue(field, patchI, values);

            comparePatch<Type>(pf, values);
            comparePatch<Type>(mixed.refValue(), values);
            comparePatch<Type>(mixed.refGrad(), refGrad);
            comparePatch<scalar>(mixed.valueFraction(), valueFraction);
        }
        else
        {
            nFixedValue++;
            ITHACAutilities::assignBCValue(field, patchI, values);
            comparePatch<Type>(pf, values);
        }
    }

    // Make sure that every branch has been executed
    EXPECT_GT(nFixedValue, 0);
    EXPECT_GT(nMixed, 0);
    EXPECT_GT(nSkipped, 0);
    EXPECT_GT(nRejected, 0);
}

// Assign non-uniform gradients with assignBCGradient to every non-coupled patch, checking that:
// - fixedGradient patches take the gradient, and evaluate to it after correctBoundaryConditions()
// - fixedFluxPressure patches are also evaluated right away, without the need of a correction
// - mixed patches take the gradient as refGrad, leaving refValue and valueFraction unchanged
// - all the other patches are rejected with an error, and left unchanged
template <class Type>
void checkAssignBCGradient(GeometricField<Type, fvPatchField, volMesh>& field)
{
    const fvMesh& mesh = field.mesh();
    List<Field<Type>> grads(field.boundaryField().size());
    label nGradient = 0;
    label nFluxPressure = 0;
    label nMixed = 0;
    label nRejected = 0;

    fillInternalField(field);

    forAll(field.boundaryField(), patchI)
    {
        const fvPatchField<Type>& pf = field.boundaryField()[patchI];
        if (pf.coupled())
        {
            continue;
        }
        SCOPED_TRACE(field.name() + " on " + mesh.boundary()[patchI].name() + ", after assignment");
        // Any non-uniform field does the job as a gradient
        grads[patchI] = patchValues<Type>(mesh, patchI);

        if (isA<fixedGradientFvPatchField<Type>>(pf))
        {
            nGradient++;
            ITHACAutilities::assignBCGradient(field, patchI, grads[patchI]);
            comparePatch<Type>(refCast<const fixedGradientFvPatchField<Type>>(pf).gradient(), grads[patchI]);

            if constexpr (std::is_same_v<Type, scalar>)
            {
                if (isA<fixedFluxPressureFvPatchScalarField>(pf))
                {
                    nFluxPressure++;
                    const Field<Type> expected(
                        pf.patchInternalField() + grads[patchI] / pf.patch().deltaCoeffs());
                    comparePatch<Type>(pf, expected);
                }
            }
        }
        else if (isA<mixedFvPatchField<Type>>(pf))
        {
            nMixed++;
            const auto& mixed = refCast<const mixedFvPatchField<Type>>(pf);
            const Field<Type> refValue(mixed.refValue());
            const scalarField valueFraction(mixed.valueFraction());

            ITHACAutilities::assignBCGradient(field, patchI, grads[patchI]);

            comparePatch<Type>(mixed.refGrad(), grads[patchI]);
            comparePatch<Type>(mixed.refValue(), refValue);
            comparePatch<scalar>(mixed.valueFraction(), valueFraction);
        }
        else
        {
            nRejected++;
            const Field<Type> before(pf);
            EXPECT_THROW(ITHACAutilities::assignBCGradient(field, patchI, grads[patchI]), Foam::error);
            comparePatch<Type>(pf, before);
        }
    }

    // Make sure that every branch has been executed
    EXPECT_GT(nGradient, 0);
    EXPECT_GT(nMixed, 0);
    EXPECT_GT(nRejected, 0);
    if constexpr (std::is_same_v<Type, scalar>)
    {
        // T has a fixedFluxPressure patch
        EXPECT_GT(nFluxPressure, 0);
    }

    // The gradient has to drive the value of fixedGradient patches once the BCs are evaluated
    field.correctBoundaryConditions();
    forAll(field.boundaryField(), patchI)
    {
        const fvPatchField<Type>& pf = field.boundaryField()[patchI];
        if (!pf.coupled() && isA<fixedGradientFvPatchField<Type>>(pf))
        {
            SCOPED_TRACE(field.name() + " on " + mesh.boundary()[patchI].name() + ", after correction");
            const Field<Type> expected(pf.patchInternalField() + grads[patchI] / pf.patch().deltaCoeffs());
            comparePatch<Type>(pf, expected);
        }
    }
}

// Check that the Eigen and uniform overloads of assignBCValue and assignBCGradient give
// the same result as the Field overload, on the patches each function accepts
template <class Type>
void checkAssignBCOverloads(GeometricField<Type, fvPatchField, volMesh>& field, const Type& uniform)
{
    fillInternalField(field);
    GeometricField<Type, fvPatchField, volMesh> reference("reference", field);

    forAll(field.boundaryField(), patchI)
    {
        const fvPatchField<Type>& pf = field.boundaryField()[patchI];
        if (pf.coupled() || isA<zeroGradientFvPatchField<Type>>(pf))
        {
            continue;
        }
        SCOPED_TRACE(field.name() + " on " + field.mesh().boundary()[patchI].name());
        const Field<Type> values(patchValues<Type>(field.mesh(), patchI));
        const Field<Type> uniformValues(values.size(), uniform);
        const bool isGradient = isA<fixedGradientFvPatchField<Type>>(pf);
        const bool isMixed = isA<mixedFvPatchField<Type>>(pf);

        if (!isGradient)
        {
            ITHACAutilities::assignBCValue(reference, patchI, values);
            ITHACAutilities::assignBCValue(field, patchI, Foam2Eigen::field2Eigen(values));
            isSamePatch<Type>(field.boundaryField()[patchI], reference.boundaryField()[patchI]);

            ITHACAutilities::assignBCValue(reference, patchI, uniformValues);
            ITHACAutilities::assignBCValue(field, patchI, uniform);
            isSamePatch<Type>(field.boundaryField()[patchI], reference.boundaryField()[patchI]);
        }

        if (isGradient || isMixed)
        {
            ITHACAutilities::assignBCGradient(reference, patchI, values);
            ITHACAutilities::assignBCGradient(field, patchI, Foam2Eigen::field2Eigen(values));
            isSamePatch<Type>(field.boundaryField()[patchI], reference.boundaryField()[patchI]);

            ITHACAutilities::assignBCGradient(reference, patchI, uniformValues);
            ITHACAutilities::assignBCGradient(field, patchI, uniform);
            isSamePatch<Type>(field.boundaryField()[patchI], reference.boundaryField()[patchI]);
        }
    }
}

// Assign the linear function to all the patches of the field with assignPatchValue,
// then check the patches right after the assignment and after correctBoundaryConditions()
template <class Type>
void checkAssignPatchValue(GeometricField<Type, fvPatchField, volMesh>& field)
{
    const fvMesh& mesh = field.mesh();
    List<Field<Type>> values(field.boundaryField().size());
    // The refGrad and valueFraction of mixed patches must not change
    List<Field<Type>> refGrads(field.boundaryField().size());
    List<scalarField> valueFractions(field.boundaryField().size());
    label nGradient = 0;
    label nMixed = 0;

    fillInternalField(field);

    forAll(field.boundaryField(), patchI)
    {
        // SCOPED_TRACE adds a message to the output in case of failure, so we know which patch failed
        SCOPED_TRACE(field.name() + " on " + mesh.boundary()[patchI].name() + ", after assignment");
        const fvPatchField<Type>& pf = field.boundaryField()[patchI];
        const vectorField& faceCentres = mesh.Cf().boundaryField()[patchI];

        values[patchI].setSize(faceCentres.size());
        forAll(faceCentres, faceI)
        {
            values[patchI][faceI] = linearCombination<Type>(faceCentres[faceI]);
        }

        if (isA<mixedFvPatchField<Type>>(pf))
        {
            // After the reconstruction we want refGrad and valueFraction to be unchanged
            const auto& mixed = refCast<const mixedFvPatchField<Type>>(pf);
            refGrads[patchI] = mixed.refGrad();
            valueFractions[patchI] = mixed.valueFraction();
        }

        ITHACAutilities::assignPatchValue(field, patchI, values[patchI]);

        comparePatch<Type>(pf, values[patchI]);

        if (isA<fixedGradientFvPatchField<Type>>(pf))
        {
            nGradient++;
            const vectorField normals(mesh.boundary()[patchI].nf());
            Field<Type> expected(normals.size());
            forAll(normals, faceI)
            {
                expected[faceI] = exactGradient<Type>(normals[faceI]);
            }
            comparePatch<Type>(refCast<const fixedGradientFvPatchField<Type>>(pf).gradient(), expected);
        }
        else if (isA<mixedFvPatchField<Type>>(pf))
        {
            nMixed++;
            const auto& mixed = refCast<const mixedFvPatchField<Type>>(pf);
            comparePatch<Type>(mixed.refValue(), values[patchI]);
            comparePatch<Type>(mixed.refGrad(), refGrads[patchI]);
            comparePatch<scalar>(mixed.valueFraction(), valueFractions[patchI]);
        }
    }

    // Make sure that the type specific checks have been executed
    EXPECT_GT(nGradient, 0);
    EXPECT_GT(nMixed, 0);

    field.correctBoundaryConditions();
    // After the correction, check the following:
    // - fixedValue, calculated and fixedGradient types keep the assigned values
    // - zeroGradient types are reconstructed from the internal field
    // - processor types take the values of the neighbouring cells on the other rank
    // - mixed types are reconstructed from the internal field and the refGrad and valueFraction are unchanged
    forAll(field.boundaryField(), patchI)
    {
        SCOPED_TRACE(field.name() + " on " + mesh.boundary()[patchI].name() + ", after correction");
        const fvPatchField<Type>& pf = field.boundaryField()[patchI];

        if (pf.coupled())
        {
            // Processor patches receive the cell values of the neighbouring rank.
            // On these patches mesh.C() holds the neighbouring cell centres
            const vectorField& neighbourCentres = mesh.C().boundaryField()[patchI];
            Field<Type> expected(neighbourCentres.size());
            forAll(neighbourCentres, faceI)
            {
                expected[faceI] = linearCombination<Type>(neighbourCentres[faceI]);
            }
            comparePatch<Type>(pf, expected);
        }
        else if (isA<zeroGradientFvPatchField<Type>>(pf))
        {
            comparePatch<Type>(pf, pf.patchInternalField()());
        }
        else if (isA<mixedFvPatchField<Type>>(pf))
        {
            const auto& mixed = refCast<const mixedFvPatchField<Type>>(pf);
            const scalarField& f = mixed.valueFraction();
            const Field<Type> expected(
                f * mixed.refValue()
                + (1.0 - f) * (pf.patchInternalField() + mixed.refGrad() / pf.patch().deltaCoeffs()));
            comparePatch<Type>(pf, expected);
        }
        else
        {
            comparePatch<Type>(pf, values[patchI]);
        }
    }
}

template <class Type>
void checkAssignPatchOverloads(
    GeometricField<Type, fvPatchField, volMesh>& field,
    const Type& uniform
)
{
  fillInternalField(field);
  GeometricField<Type, fvPatchField, volMesh> reference("reference", field);


  forAll(field.boundaryField(), patchI)
  {
    SCOPED_TRACE(field.name() + " on " + field.mesh().boundary()[patchI].name());
    const vectorField& faceCentres = field.mesh().Cf().boundaryField()[patchI];
    Field<Type> values(faceCentres.size());
    forAll(faceCentres, faceI)
    {
      values[faceI] = linearCombination<Type>(faceCentres[faceI]);
    }

    // Here we simply check the 2 overloads (eigen and uniform) produce the same result as the reference assignment
    ITHACAutilities::assignPatchValue(reference, patchI, values);
    ITHACAutilities::assignPatchValue(field, patchI, Foam2Eigen::field2Eigen(values));
    isSamePatch<Type>(field.boundaryField()[patchI], reference.boundaryField()[patchI]);

    // Unifrom assignment
    ITHACAutilities::assignPatchValue(reference, patchI, Field<Type>(values.size(), uniform));
    ITHACAutilities::assignPatchValue(field, patchI, uniform);
    isSamePatch<Type>(field.boundaryField()[patchI], reference.boundaryField()[patchI]);
  }
}

class AssignTest : public testing::Test
{
protected:
    void SetUp() override
    {
        Foam::FatalError.throwExceptions();
    }

    void TearDown() override
    {
        Foam::FatalError.dontThrowExceptions();
        if (Pstream::parRun())
        {
            UPstream::barrier(UPstream::worldComm);
        }
    }

    Case& testCase() { return *foamCase; }
};

} // namespace

TEST_F(AssignTest, AssignPatchValue)
{
    fvMesh& mesh = testCase().mesh();
    volScalarField T = readTemplate<volScalarField>(mesh, "T");
    volVectorField U = readTemplate<volVectorField>(mesh, "U");

    checkAssignPatchValue(T);
    checkAssignPatchValue(U);
}

TEST_F(AssignTest, AssignPatchValueOverloads)
{
  // Similar, but we test overloads for Eigen and uniform assignment
  fvMesh& mesh = testCase().mesh();
  volScalarField T = readTemplate<volScalarField>(mesh, "T");
  volVectorField U = readTemplate<volVectorField>(mesh, "U");

  checkAssignPatchOverloads(T, scalar(42.0));
  checkAssignPatchOverloads(U, vector(-3.0, 6.0, 9.0));
}

TEST_F(AssignTest, AssignBCValue)
{
    fvMesh& mesh = testCase().mesh();
    volScalarField T = readTemplate<volScalarField>(mesh, "T");
    volVectorField U = readTemplate<volVectorField>(mesh, "U");

    checkAssignBCValue(T);
    checkAssignBCValue(U);
}

TEST_F(AssignTest, AssignBCGradient)
{
    fvMesh& mesh = testCase().mesh();
    volScalarField T = readTemplate<volScalarField>(mesh, "T");
    volVectorField U = readTemplate<volVectorField>(mesh, "U");

    checkAssignBCGradient(T);
    checkAssignBCGradient(U);
}

TEST_F(AssignTest, AssignBCOverloads)
{
    fvMesh& mesh = testCase().mesh();
    volScalarField T = readTemplate<volScalarField>(mesh, "T");
    volVectorField U = readTemplate<volVectorField>(mesh, "U");

    checkAssignBCOverloads(T, scalar(42.0));
    checkAssignBCOverloads(U, vector(-3.0, 6.0, 9.0));
}

int main(int argc, char** argv)
{
    OpenFOAMTest::setArguments(argc, argv);
    testing::InitGoogleTest(&argc, argv);

    foamCase = std::make_unique<Case>(argc, argv);
    const int result = RUN_ALL_TESTS();
    foamCase.reset();

    return result;
}
