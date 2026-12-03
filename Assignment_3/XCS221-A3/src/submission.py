from typing import List, Tuple

from mapUtil import (
    CityMap,
    computeDistance,
    createStanfordMap,
    locationFromTag,
    makeTag,
)
from util import Heuristic, SearchProblem, State, UniformCostSearch


# *IMPORTANT* :: A key part of this assignment is figuring out how to model states
# effectively. We've defined a class `State` to help you think through this, with a
# field called `memory`.
#
# As you implement the different types of search problems below, think about what
# `memory` should contain to enable efficient search!
#   > Check out the docstring for `State` in `util.py` for more details and code.

########################################################################################
# Problem 2a: Modeling the Shortest Path Problem.


class ShortestPathProblem(SearchProblem):
    """
    Defines a search problem that corresponds to finding the shortest path
    from `startLocation` to any location with the specified `endTag`.
    """

    def __init__(self, startLocation: str, endTag: str, cityMap: CityMap):
        self.startLocation = startLocation
        self.endTag = endTag
        self.cityMap = cityMap

    def startState(self) -> State:
        # ### START CODE HERE ###
        return State(self.startLocation)
        # ### END CODE HERE ###

    def isEnd(self, state: State) -> bool:
        # ### START CODE HERE ###
        return self.endTag in self.cityMap.tags[state.location]
        # ### END CODE HERE ###

    def successorsAndCosts(self, state: State) -> List[Tuple[str, State, float]]:
        # ### START CODE HERE ###
        return [
            (nextLocation, State(nextLocation), distance)
            for nextLocation, distance in self.cityMap.distances[state.location].items()
        ]
        # ### END CODE HERE ###


########################################################################################
# Problem 2b: Custom -- Plan a Route through Stanford


def getStanfordShortestPathProblem() -> ShortestPathProblem:
    """
    Create your own search problem using the map of Stanford, specifying your own
    `startLocation`/`endTag`. If you prefer, you may create a new map using via
    `createCustomMap()`.

    Run `python mapUtil.py > readableStanfordMap.txt` to dump a file with a list of
    locations and associated tags; you might find it useful to search for the following
    tag keys (amongst others):
        - `landmark=` - Hand-defined landmarks (from `data/stanford-landmarks.json`)
        - `amenity=`  - Various amenity types (e.g., "park", "food")
        - `parking=`  - Assorted parking options (e.g., "underground")
    """
    cityMap = createStanfordMap()

    # Or, if you would rather use a custom map, you can uncomment the following!
    # cityMap = createCustomMap("data/custom.pbf", "data/custom-landmarks".json")

    startLocation, endTag = None, None

    # ### START CODE HERE ###
    startLocation = locationFromTag(makeTag("landmark", "lathrop_library"), cityMap)
    endTag = makeTag("amenity", "food")
    # ### END CODE HERE ###
    return ShortestPathProblem(startLocation, endTag, cityMap)


########################################################################################
# Problem 3a: Modeling the Waypoints Shortest Path Problem.


class WaypointsShortestPathProblem(SearchProblem):
    """
    Defines a search problem that corresponds to finding the shortest path from
    `startLocation` to any location with the specified `endTag` such that the path also
    traverses locations that cover the set of tags in `waypointTags`.

    Think carefully about what `memory` representation your States should have!
    """
    def __init__(
        self, startLocation: str, waypointTags: List[str], endTag: str, cityMap: CityMap
    ):
        self.startLocation = startLocation
        self.endTag = endTag
        self.cityMap = cityMap

        # We want waypointTags to be consistent/canonical (sorted) and hashable (tuple)
        self.waypointTags = tuple(sorted(waypointTags))

    def startState(self) -> State:
        # ### START CODE HERE ###
        remainingTags = tuple(
            sorted(set(self.waypointTags) - set(self.cityMap.tags[self.startLocation]))
        )
        return State(self.startLocation, remainingTags)
        # ### END CODE HERE ###

    def isEnd(self, state: State) -> bool:
        # ### START CODE HERE ###
        return self.endTag in self.cityMap.tags[state.location] and len(state.memory) == 0
        # ### END CODE HERE ###

    def successorsAndCosts(self, state: State) -> List[Tuple[str, State, float]]:
        # ### START CODE HERE ###
        successors = []
        for nextLocation, distance in self.cityMap.distances[state.location].items():
            remainingTags = tuple(
                sorted(set(state.memory) - set(self.cityMap.tags[nextLocation]))
            )
            successors.append(
                (nextLocation, State(nextLocation, remainingTags), distance)
            )
        return successors
        # ### END CODE HERE ###


########################################################################################
# Problem 3c: Custom -- Plan a Route with Unordered Waypoints through Stanford


def getStanfordWaypointsShortestPathProblem() -> WaypointsShortestPathProblem:
    """
    Create your own search problem using the map of Stanford, specifying your own
    `startLocation`/`waypointTags`/`endTag`.

    Similar to Problem 2b, use `readableStanfordMap.txt` to identify potential
    locations and tags.
    """
    cityMap = createStanfordMap()

    startTag = None
    startLocation = None
    waypointTags = None
    endTag = None

    # ### START CODE HERE ###
    startTag = makeTag("landmark", "lathrop_library")
    startLocation = locationFromTag(startTag, cityMap)
    waypointTags = [makeTag("landmark", "gates"), makeTag("landmark", "evgr_a")]
    endTag = makeTag("landmark", "stanford_stadium")
    # ### END CODE HERE ###
    return WaypointsShortestPathProblem(startLocation, waypointTags, endTag, cityMap)


########################################################################################
# Problem 4a: A* to UCS reduction

# Turn an existing SearchProblem (`problem`) you are trying to solve with a
# Heuristic (`heuristic`) into a new SearchProblem (`newSearchProblem`), such
# that running uniform cost search on `newSearchProblem` is equivalent to
# running A* on `problem` subject to `heuristic`.
#
# This process of translating a model of a problem + extra constraints into a
# new instance of the same problem is called a reduction; it's a powerful tool
# for writing down "new" models in a language we're already familiar with.


def aStarReduction(problem: SearchProblem, heuristic: Heuristic) -> SearchProblem:
    class NewSearchProblem(SearchProblem):
        def startState(self) -> State:
            # ### START CODE HERE ###
            return problem.startState()
            # ### END CODE HERE ###

        def isEnd(self, state: State) -> bool:
            # ### START CODE HERE ###
            return problem.isEnd(state)
            # ### END CODE HERE ###

        def successorsAndCosts(self, state: State) -> List[Tuple[str, State, float]]:
            # ### START CODE HERE ###
            successors = []
            for action, newState, cost in problem.successorsAndCosts(state):
                newCost = cost + heuristic.evaluate(newState) - heuristic.evaluate(state)
                successors.append((action, newState, newCost))
            return successors
            # ### END CODE HERE ###

    return NewSearchProblem()


########################################################################################
# Problem 4b: "straight-line" heuristic for A*


class StraightLineHeuristic(Heuristic):
    """
    Estimate the cost between locations as the straight-line distance.
        > Hint: you might consider using `computeDistance` defined in `mapUtil.py`
    """
    def __init__(self, endTag: str, cityMap: CityMap):
        self.endTag = endTag
        self.cityMap = cityMap

        # Precompute
        # ### START CODE HERE ###
        self.endGeoLocations = [
            cityMap.geoLocations[location]
            for location, tags in cityMap.tags.items()
            if endTag in tags
        ]
        # ### END CODE HERE ###

    def evaluate(self, state: State) -> float:
        # ### START CODE HERE ###
        geoLocation = self.cityMap.geoLocations[state.location]
        return min(
            computeDistance(geoLocation, endGeoLocation)
            for endGeoLocation in self.endGeoLocations
        )
        # ### END CODE HERE ###


########################################################################################
# Problem 4c: "no waypoints" heuristic for A*


class NoWaypointsHeuristic(Heuristic):
    """
    Returns the minimum distance from `startLocation` to any location with `endTag`,
    ignoring all waypoints.
    """
    def __init__(self, endTag: str, cityMap: CityMap):
        """
        Precompute cost of shortest path from each location to a location with the desired endTag
        """
        # Define a reversed shortest path problem from a special END state
        # (which connects via 0 cost to all end locations) to `startLocation`.
        class ReverseShortestPathProblem(SearchProblem):
            def startState(self) -> State:
                """
                Return special "END" state
                """
                # ### START CODE HERE ###
                return State("END")
                # ### END CODE HERE ###

            def isEnd(self, state: State) -> bool:
                """
                Return False for each state.
                Because there is *not* a valid end state (`isEnd` always returns False),
                UCS will exhaustively compute costs to *all* other states.
                """
                # ### START CODE HERE ###
                return False
                # ### END CODE HERE ###

            def successorsAndCosts(
                self, state: State
            ) -> List[Tuple[str, State, float]]:
                # If current location is the special "END" state,
                # return all the locations with the desired endTag and cost 0
                # (i.e, we connect the special location "END" with cost 0 to all locations with endTag)
                # Else, return all the successors of current location and their corresponding distances according to the cityMap
                # ### START CODE HERE ###
                if state.location == "END":
                    return [
                        (location, State(location), 0.0)
                        for location, tags in cityMap.tags.items()
                        if endTag in tags
                    ]
                return [
                    (nextLocation, State(nextLocation), distance)
                    for nextLocation, distance in cityMap.distances[state.location].items()
                ]
                # ### END CODE HERE ###

        # Call UCS.solve on our `ReverseShortestPathProblem` instance. Because there is
        # *not* a valid end state (`isEnd` always returns False), will exhaustively
        # compute costs to *all* other states.
        # ### START CODE HERE ###
        ucs = UniformCostSearch(verbose=0)
        ucs.solve(ReverseShortestPathProblem())
        # ### END CODE HERE ###

        # Now that we've exhaustively computed costs from any valid "end" location
        # (any location with `endTag`), we can retrieve `ucs.pastCosts`; this stores
        # the minimum cost path to each state in our state space.
        #   > Note that we're making a critical assumption here: costs are symmetric!
        # ### START CODE HERE ###
        self.pastCosts = ucs.pastCosts
        # ### END CODE HERE ###

    def evaluate(self, state: State) -> float:
        # ### START CODE HERE ###
        return self.pastCosts[state.location]
        # ### END CODE HERE ###
