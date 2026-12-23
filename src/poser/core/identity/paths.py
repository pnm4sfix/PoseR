"""Join pieces to one path through the video per animal."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from ..exceptions import IdentityError
from ..schemas.identity import IdentityConfig, PieceNames
from .pieces import find_ends
from .recording import Recording


@dataclass(frozen=True, slots=True)
class Links:
    """Steps that an animal can take from one node to the next.

    A node is a piece, or a moment that the animal waits in hiding. Pieces have the
    first numbers.
    """

    start: np.ndarray  # -1 for the start of the video
    end: np.ndarray  # -1 for the end of the video
    cost: np.ndarray  # negative costs are rewards


class PathBuilder:
    """Joins pieces to one path per animal, at the lowest total cost.

    An unlikely name costs a lot. A piece that starts where another one just ended is
    rewarded. An animal that hid in a nest should come out of the same nest.

    Args:
        piece: Piece number of each picture, (P,).
        nests: Corner points of each hiding place, as x, y in video pixels.
    """

    def __init__(
        self,
        config: IdentityConfig,
        recording: Recording,
        piece: np.ndarray,
        nests: list[np.ndarray],
    ) -> None:
        self._config = config
        self._piece = piece
        self._length = np.bincount(piece)
        ends = np.array(find_ends(piece))
        place = recording.center / recording.body_length
        self._start_moment, self._end_moment = recording.moment[ends]
        self._start_place, self._end_place = place[ends]
        self._nests = [nest / recording.body_length for nest in nests]
        self._links = self._find_links()

    def build(self, chances: np.ndarray, given: dict[int, int]) -> PieceNames:
        """Find the best paths.

        Args:
            chances: The chance of each of N names for each picture, (P, N).
            given: Index of the animal in each piece that a person named.

        Raises:
            IdentityError: If no best answer is found in time.
        """
        name = self._solve(self._calculate_name_costs(chances, given))
        chance = chances[np.arange(len(chances)), name[self._piece]]
        confidence = np.bincount(self._piece, chance) / self._length
        confidence[name < 0] = 0
        for piece, animal in given.items():
            name[piece], confidence[piece] = animal, 1
        return PieceNames(name, confidence)

    def _calculate_name_costs(
        self, chances: np.ndarray, given: dict[int, int]
    ) -> np.ndarray:
        """Calculate the cost of giving each name to each piece, (K, N)."""
        cost = np.zeros((len(self._length), chances.shape[1]))
        np.add.at(cost, self._piece, -np.log(np.clip(chances, 1e-4, 1)))
        cost -= cost.min(axis=1, keepdims=True)
        # A person's names count more than everything else together.
        much = 1000 + cost.max()
        for piece, animal in given.items():
            is_seen_together = (self._start_moment <= self._end_moment[piece]) & (
                self._end_moment >= self._start_moment[piece]
            )
            cost[is_seen_together, animal] = much
            cost[piece] = 0
            cost[piece, animal] = -much
        return cost

    def _find_links(self) -> Links:
        """List all steps from piece to piece, with their costs."""
        config = self._config
        gap = self._start_moment[None, :] - self._end_moment[:, None]
        steps = self._end_place[:, None] - self._start_place[None]
        distance = np.linalg.norm(steps, axis=2)

        # The next piece starts almost at once. Close pieces are rewarded.
        is_direct = (gap >= 1) & (gap <= config.longest_short_gap)
        is_direct &= distance <= config.longest_jump
        too_far = np.maximum(0, distance - config.normal_step)
        closeness = np.maximum(0, 1 - distance / config.normal_step)

        # The animal was lost for a few seconds. In more time it can get further.
        is_lost = (gap > config.longest_short_gap) & (gap <= config.longest_gap)
        is_lost &= distance <= config.normal_step + 0.27 * gap

        # A path can begin and end anywhere, but hardly where another piece goes on.
        goes_on = is_direct & (distance <= config.clear_continuation)
        has_next, has_previous = goes_on.any(axis=1), goes_on.any(axis=0)
        pieces = np.arange(len(self._length))
        outside = np.full(len(pieces), -1)
        links = [
            Links(outside, pieces, has_previous * config.broken_path_penalty),
            Links(pieces, outside, has_next * config.broken_path_penalty),
        ]
        for is_possible, price in (
            (is_direct, 0.75 * too_far - 4 * closeness),
            (is_lost, 0.3 * gap),
        ):
            start, end = np.nonzero(is_possible)
            links.append(Links(start, end, price[start, end]))
        return self._join([*links, *self._find_hidden_links(has_next, has_previous)])

    def _find_hidden_links(
        self, has_next: np.ndarray, has_previous: np.ndarray
    ) -> list[Links]:
        """List the steps into, through and out of each hiding place.

        Args:
            has_next: Whether another piece clearly goes on where a piece ends, (K,).
            has_previous: Whether another piece clearly ended where it starts, (K,).
        """
        # An animal hardly hid where another piece clearly goes on. This has a price,
        # but it can happen: one goes into a nest while another one comes out.
        price = self._config.wrong_nest_penalty
        end_price, start_price = has_next * price, has_previous * price
        chains, first_node = [], len(self._length)
        for nest in self._nests:
            leaving = self._is_near(self._end_place, nest)
            returning = self._is_near(self._start_place, nest)
            chains.append(
                self._wait_in_hiding(
                    leaving, returning, end_price, start_price, first_node
                )
            )
            first_node += leaving.sum() + returning.sum()
        # A nest may be missing, or the animal came out unseen, so any other place is
        # possible too, at a price.
        anywhere = np.ones(len(self._length), bool)
        end_price = end_price + price
        chains.append(
            self._wait_in_hiding(anywhere, anywhere, end_price, start_price, first_node)
        )
        return chains

    def _wait_in_hiding(
        self,
        leaving: np.ndarray,
        returning: np.ndarray,
        end_price: np.ndarray,
        start_price: np.ndarray,
        first_node: int,
    ) -> Links:
        """Connect pieces through one hiding place.

        The place is a chain of nodes in the order of time. An animal enters the chain
        when its piece ends, moves along, and leaves it where another piece starts.
        This needs far fewer links than connecting every end with every later start.
        """
        leaving, returning = np.flatnonzero(leaving), np.flatnonzero(returning)
        hidden_from = self._end_moment[leaving] + self._config.longest_short_gap
        moment = np.concatenate([self._start_moment[returning], hidden_from])
        is_entry = np.arange(len(moment)) >= len(returning)
        nodes = first_node + np.arange(len(moment))
        node_of = np.empty(len(moment), int)
        node_of[np.lexsort((is_entry, moment))] = nodes
        start = [node_of[~is_entry], leaving, nodes[:-1]]
        end = [returning, node_of[is_entry], nodes[1:]]
        cost = [start_price[returning], end_price[leaving], np.zeros(len(nodes[1:]))]
        return Links(np.concatenate(start), np.concatenate(end), np.concatenate(cost))

    def _is_near(self, places: np.ndarray, nest: np.ndarray) -> np.ndarray:
        """Tell for each place whether it is in or next to a nest."""
        corners = nest.astype(np.float32)
        depth = [
            cv2.pointPolygonTest(corners, (float(x), float(y)), measureDist=True)
            for x, y in places
        ]
        return np.array(depth) >= -self._config.nest_distance

    @staticmethod
    def _join(links: list[Links]) -> Links:
        """Put several lists of links together."""
        return Links(
            np.concatenate([link.start for link in links]),
            np.concatenate([link.end for link in links]),
            np.concatenate([link.cost for link in links]).astype(float),
        )

    def _solve(self, cost: np.ndarray) -> np.ndarray:
        """Find the cheapest paths.

        For each animal there is one yes/no question per piece ("is it this animal?")
        and one per link ("does it take this step?"). A solver finds the best answer to
        all of them together.

        Returns:
            The name of each piece, (K,), or -1 if it is on no path.
        """
        pieces, names = cost.shape
        reward = self._config.naming_reward * self._length
        prices = [
            np.concatenate([cost[:, name] - reward, self._links.cost])
            for name in range(names)
        ]
        solution = milp(
            np.concatenate(prices),
            constraints=self._make_rules(names),
            integrality=np.ones(names * len(prices[0])),
            bounds=Bounds(0, 1),
            options={"mip_rel_gap": 1e-7, "time_limit": self._config.longest_search},
        )
        if solution.status != 0:
            raise IdentityError(
                "The paths of the animals could not be worked out in time. Name more "
                f"pieces and try again. ({solution.message})"
            )
        is_named = solution.x.reshape(names, -1)[:, :pieces] > 0.5
        return np.where(is_named.any(axis=0), is_named.argmax(axis=0), -1)

    def _make_rules(self, names: int) -> list[LinearConstraint]:
        """Write the rules for paths as equations for the solver."""
        pieces, links = len(self._length), len(self._links.cost)
        nodes = max(pieces, self._links.start.max() + 1, self._links.end.max() + 1)
        is_named = sparse.identity(pieces, format="csr")
        arrives = self._touches(self._links.end, nodes)
        departs = self._touches(self._links.start, nodes)
        begins = sparse.csr_matrix(self._links.start == -1, dtype=float)
        finishes = sparse.csr_matrix(self._links.end == -1, dtype=float)

        # For one animal: arrive once at each of its pieces, depart from every node as
        # often as it arrived there, begin once and finish once.
        one_animal = sparse.vstack(
            [
                sparse.hstack([-is_named, arrives[:pieces]]),
                sparse.hstack([sparse.csr_matrix((nodes, pieces)), arrives - departs]),
                sparse.hstack([sparse.csr_matrix((1, pieces)), begins]),
                sparse.hstack([sparse.csr_matrix((1, pieces)), finishes]),
            ]
        )
        answers = np.tile(np.append(np.zeros(pieces + nodes), [1, 1]), names)
        every_animal = sparse.block_diag([one_animal] * names, format="csr")

        # For all animals together: a piece gets at most one name.
        no_links = sparse.csr_matrix((pieces, links))
        one_name = sparse.hstack([is_named, no_links] * names, format="csr")
        return [
            LinearConstraint(every_animal, answers, answers),
            LinearConstraint(one_name, 0, 1),
        ]

    @staticmethod
    def _touches(node_of_link: np.ndarray, nodes: int) -> sparse.csr_matrix:
        """Build a (nodes, links) table with a 1 where a link touches a node."""
        links = np.flatnonzero(node_of_link >= 0)
        shape = (nodes, len(node_of_link))
        ones = np.ones(len(links))
        return sparse.csr_matrix((ones, (node_of_link[links], links)), shape=shape)
