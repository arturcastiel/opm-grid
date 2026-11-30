/*
  Copyright 2026 Equinor ASA.

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
#include <config.h>

#define BOOST_TEST_MODULE RefinedDistributionTests
#include <boost/test/unit_test.hpp>

#include <opm/grid/CpGrid.hpp>

#include <dune/common/parallel/mpihelper.hh>
#include <dune/grid/common/rangegenerators.hh>

#include <opm/input/eclipse/Deck/Deck.hpp>
#include <opm/input/eclipse/EclipseState/EclipseState.hpp>
#include <opm/input/eclipse/Parser/Parser.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

struct MPIFixture
{
    MPIFixture()
    {
        auto& argc = boost::unit_test::framework::master_test_suite().argc;
        auto& argv = boost::unit_test::framework::master_test_suite().argv;
        Dune::MPIHelper::instance(argc, argv);
    }
};

BOOST_GLOBAL_FIXTURE(MPIFixture);

namespace
{

// Sends each cell's volume and centroid from the global leaf; the receiver compares with its own.
class GeometryCheckHandle
{
public:
    using DataType = double;
    bool contains(int, int codim) const { return codim == 0; }
    bool fixedSize(int, int) const { return true; }
    template <class T> std::size_t size(const T&) const { return 4; }
    template <class B, class T> void gather(B& buffer, const T& e) const
    {
        const auto geometry = e.geometry();
        buffer.write(geometry.volume());
        for (const auto x : geometry.center()) {
            buffer.write(x);
        }
    }
    template <class B, class T> void scatter(B& buffer, const T& e, std::size_t)
    {
        const auto geometry = e.geometry();
        double value = 0.0;
        buffer.read(value);
        double mismatch = std::abs(value - geometry.volume());
        for (const auto x : geometry.center()) {
            buffer.read(value);
            mismatch = std::max(mismatch, std::abs(value - x));
        }
        mismatches += (mismatch > 1e-10) ? 1 : 0;
        ++received;
    }
    int mismatches = 0;
    int received = 0;
};

void makeRefinedGrid(Dune::CpGrid& grid)
{
    const auto deck = Opm::Parser{}.parseString(R"(RUNSPEC
DIMENS
 12 1 1 /
GRID
CARFIN
'LGR1' 3 6 1 1 1 1 8 2 2 /
ENDFIN
DX
 12*1 /
DY
 12*1 /
DZ
 12*1 /
TOPS
 12*0 /
ACTNUM
 1 0 10*1 /
PORO
 12*0.2 /
)");
    Opm::EclipseState state(deck);
    auto eclGrid = state.getInputGrid();
    grid.setLgrBackend(Opm::Refinement::Backend::Conforming);
    grid.processEclipseFormat(&eclGrid, &state, false, false, false);
    grid.addLgrsUpdateLeafView({{2, 2, 2}}, {{2, 0, 0}}, {{6, 1, 1}}, {"LGR1"});
}

} // anonymous namespace

BOOST_AUTO_TEST_CASE(externalPartitionUsesCompressedLevelZeroIndices)
{
    Dune::CpGrid grid;
    const auto comm = grid.comm();
    if (comm.size() < 2 || comm.size() > 11) {
        return;
    }
    makeRefinedGrid(grid);

    const bool root = comm.rank() == 0;
    const std::vector<int> leafParts(root ? grid.numCells() : 0, 0);
    BOOST_CHECK_THROW(grid.loadBalance(leafParts), std::logic_error);

    std::vector<int> parts(root ? grid.numCells(0) : 0);
    for (std::size_t cell = 0; cell < parts.size(); ++cell) {
        parts[cell] = cell % comm.size();
    }
    auto invalidParts = parts;
    if (root) {
        invalidParts.front() = comm.size();
    }
    BOOST_CHECK_THROW(grid.loadBalance(invalidParts), std::logic_error);

    GeometryCheckHandle handle;
    BOOST_REQUIRE(grid.loadBalance(handle, parts));
    BOOST_CHECK_EQUAL(grid.maxLevel(), 0);
    BOOST_CHECK_EQUAL(handle.mismatches, 0);
    BOOST_CHECK_EQUAL(handle.received, grid.numCells());

    int owned = 0;
    for (const auto& element : Dune::elements(grid.leafGridView(), Dune::Partitions::interior)) {
        ++owned;
        const int cartesian = grid.globalCell()[element.index()];
        BOOST_CHECK_NE(cartesian, 1);
        const int compressed = cartesian > 1 ? cartesian - 1 : cartesian;
        BOOST_CHECK_EQUAL(compressed % comm.size(), comm.rank());
    }
    BOOST_CHECK_EQUAL(comm.sum(owned), 7 + 4 * 8);
}

BOOST_AUTO_TEST_CASE(refinedLeafRejectsUnsupportedPartitioningOptions)
{
    Dune::CpGrid grid;
    if (grid.comm().size() < 2) {
        return;
    }
    makeRefinedGrid(grid);
    GeometryCheckHandle handle;
    const auto checkRefusal = [&](int partitionMethod, bool serialPartitioning, bool allowDistributedWells) {
        BOOST_CHECK_EXCEPTION(
            grid.loadBalance(handle, Dune::EdgeWeightMethod::uniformEdgeWgt, nullptr, {}, serialPartitioning,
                             nullptr, false, false, 1, partitionMethod, 1.1, allowDistributedWells),
            std::logic_error,
            [](const std::logic_error& error) {
                return std::string(error.what()).find("requires parallel Zoltan GraphOfGrid") != std::string::npos;
            });
    };

    checkRefusal(Dune::PartitionMethod::zoltanGoG, true, false);
    checkRefusal(Dune::PartitionMethod::zoltanGoG, false, true);
    checkRefusal(Dune::PartitionMethod::zoltan, false, false);
    checkRefusal(Dune::PartitionMethod::metis, true, false);
    checkRefusal(Dune::PartitionMethod::simple, false, false);
    BOOST_CHECK(!grid.isDistributed());
}

// Refined before load balancing, the leaf is distributed whole and balanced by refined cells.
BOOST_AUTO_TEST_CASE(refinedLeafIsDistributedAndBalanced)
{
    // Half the grid refined 2x2x2: 288 coarse + 288*8 refined cells, unit volume each coarse cell.
    const std::string deckString = R"(RUNSPEC
DIMENS
 12 12 4 /
GRID
CARFIN
'LGR1' 1 6 1 12 1 4 12 24 8 /
ENDFIN
DX
 576*1 /
DY
 576*1 /
DZ
 576*1 /
TOPS
 144*0 /
PORO
 576*0.2 /
)";
    const auto deck = Opm::Parser{}.parseString(deckString);
    Opm::EclipseState state(deck);
    auto eclGrid = state.getInputGrid();

    Dune::CpGrid grid;
    grid.setLgrBackend(Opm::Refinement::Backend::Conforming);
    grid.processEclipseFormat(&eclGrid, &state, false, false, false);
    grid.addLgrsUpdateLeafView({{2, 2, 2}}, {{0, 0, 0}}, {{6, 12, 4}}, {"LGR1"});

    GeometryCheckHandle handle;
    if (grid.comm().size() > 1) {
        grid.loadBalance(handle, Dune::EdgeWeightMethod::uniformEdgeWgt, nullptr, {}, /*serialPartitioning=*/false);
    }

    int interior = 0;
    double volume = 0.0;
    for (const auto& element : Dune::elements(grid.leafGridView(), Dune::Partitions::interior)) {
        ++interior;
        volume += element.geometry().volume();
    }
    const auto& comm = grid.comm();
    BOOST_CHECK_EQUAL(comm.sum(interior), 288 + 288*8);
    BOOST_CHECK_CLOSE(comm.sum(volume), 576.0, 1e-10);
    if (comm.size() > 1) {
        BOOST_CHECK_EQUAL(comm.sum(handle.mismatches), 0);
        BOOST_CHECK_EQUAL(handle.received, grid.leafGridView().size(0));
        // Unweighted, the ranks holding the refined half would own about 8 times the cells.
        const double average = (288.0 + 288*8) / comm.size();
        BOOST_CHECK_LT(comm.max(interior), 1.3 * average);
        BOOST_CHECK_GT(comm.min(interior), 0.7 * average);
    }
}

// Refined before load balancing, a box with a host MINPV removes is refined on
// the rank holding the grid like any other, and distributed whole.
BOOST_AUTO_TEST_CASE(boxWithRemovedHostRefinesBeforeLoadBalancing)
{
    const std::string deckString = R"(RUNSPEC
DIMENS
 12 12 4 /
GRID
CARFIN
'LGR1' 1 6 1 12 1 4 12 24 8 /
ENDFIN
DX
 576*1 /
DY
 576*1 /
DZ
 576*1 /
TOPS
 144*0 /
PORO
 576*0.2 /
BOX
 2 2 2 2 2 2 /
PORO
 0.001 /
ENDBOX
MINPV
 0.01 /
)";
    const auto deck = Opm::Parser{}.parseString(deckString);
    Opm::EclipseState state(deck);
    auto eclGrid = state.getInputGrid();

    Dune::CpGrid grid;
    grid.setLgrBackend(Opm::Refinement::Backend::Conforming);
    grid.processEclipseFormat(&eclGrid, &state, false, false, false);
    BOOST_REQUIRE_EQUAL(grid.comm().sum(grid.size(0)), 575);
    grid.addLgrsUpdateLeafView({{2, 2, 2}}, {{0, 0, 0}}, {{6, 12, 4}}, {"LGR1"});

    GeometryCheckHandle handle;
    if (grid.comm().size() > 1) {
        grid.loadBalance(handle, Dune::EdgeWeightMethod::uniformEdgeWgt, nullptr, {}, /*serialPartitioning=*/false);
    }

    int interior = 0;
    double volume = 0.0;
    for (const auto& element : Dune::elements(grid.leafGridView(), Dune::Partitions::interior)) {
        ++interior;
        volume += element.geometry().volume();
    }
    const auto& comm = grid.comm();
    // 288 cells outside the box, 287 hosts left inside it.
    BOOST_CHECK_EQUAL(comm.sum(interior), 288 + 287*8);
    BOOST_CHECK_CLOSE(comm.sum(volume), 575.0, 1e-10);
    if (comm.size() > 1) {
        BOOST_CHECK_EQUAL(comm.sum(handle.mismatches), 0);
    }
}
