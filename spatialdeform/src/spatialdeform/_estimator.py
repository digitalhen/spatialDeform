"""Estimator for deforming cost-weighted networks."""

from collections.abc import Callable
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._backends import embed_graph_distances
from ._geometry import deform_geometry, make_displacement_transform
from ._graph import extract_graph, prepare_working_edges, shortest_path_distances
from ._smacof import sparse_spatial_smacof


class SpatialDeformer(TransformerMixin, BaseEstimator):
    """Deform a line network so map distance represents network travel cost.

    Parameters
    ----------
    backend : {"mds", "isomap"}, default="mds"
        ``"mds"`` minimizes spatially weighted metric stress with a geographic
        anchoring penalty. ``"isomap"`` performs classical scaling on the
        graph shortest-path distances and aligns the result to the map.
    cost : str, default="travel_cost"
        Edge column used as travel cost when ``y`` is not passed to ``fit``.
    missing_cost : {"error", "drop", "length", "neighbor"} or callable, default="error"
        Policy for NaN or infinite edge costs. A callable receives ``(X,
        costs)`` and must return one resolved value per input edge.
    fallback_speed : float, default=8.0
        Working-CRS distance units per cost unit used by
        ``missing_cost="length"``. For a metric CRS and costs in seconds this
        is metres per second.
    source, target : str or None
        Edge endpoint identifier columns. When absent, rounded geometry
        endpoints define node identity.
    scale : "auto" or float, default="auto"
        Conversion from cost units to working-CRS units. Reuse a fitted
        ``scale_`` across scenarios to retain contraction/expansion magnitude.
    geo_weight : float, default=0.1
        Strength of geographic preservation. Higher values keep the deformed
        nodes closer to their original coordinates.
    geo_anchor : {"rigid", "similarity"}, default="rigid"
        Frame the geographic penalty is measured against. ``"rigid"`` anchors
        toward the reference coordinates as given, so ``geo_weight`` resists a
        uniform expansion of the whole network. ``"similarity"`` anchors toward
        the best uniformly-scaled copy of the reference (scale re-estimated each
        iteration), penalising only shape distortion and leaving overall
        growth/shrink free. Use it when the change in overall scale between
        scenarios is itself the signal -- e.g. a network that inflates at night,
        or one whose costs are near scale-proportional to geography so a rigid
        anchor would cancel the expansion instead of showing it.
    spatial_weight : {"uniform", "gaussian", "inverse"}, default="uniform"
        Pair weighting in the MDS stress objective.
    spatial_bandwidth : float or None, default=None
        Working-CRS bandwidth for non-uniform pair weights. The median
        geographic node distance is used when omitted.
    directed : bool, default=False
        Whether edge costs form a directed graph.
    directed_policy : {"mean", "min", "max"}, default="mean"
        How reciprocal directed shortest-path costs become a symmetric metric.
    auto_project : bool, default=True
        Automatically project a geographic CRS to an estimated local UTM CRS.
    n_neighbors : int, default=8
        Nearby graph nodes used to interpolate displacement at line vertices.
    displacement_power : float, default=2.0
        Inverse-distance interpolation power for non-node vertices.
    node_precision : int, default=9
        Decimal precision used when geometry endpoints define node identity.
    max_iter : int, default=300
        Maximum SMACOF iterations.
    tol : float, default=1e-6
        Relative stress convergence tolerance.

    Attributes
    ----------
    embedding_ : ndarray of shape (n_nodes, 2)
        Deformed node coordinates in ``working_crs_``.
    geographic_coordinates_ : ndarray of shape (n_nodes, 2)
        Original node coordinates in ``working_crs_``.
    graph_distances_ : ndarray of shape (n_nodes, n_nodes)
        Symmetric shortest travel-cost distances.
    node_ids_ : ndarray of shape (n_nodes,)
        Node identifiers in embedding order.
    scale_ : float
        Fitted cost-to-map-unit scale.
    stress_ : float
        Final raw weighted stress.
    normalized_stress_ : float
        Stress divided by weighted squared target distances.
    costs_ : ndarray of shape (n_edges,)
        Resolved costs aligned with the input. Dropped positions remain NaN or
        infinite and are excluded by ``edge_mask_``.
    edge_mask_ : ndarray of shape (n_edges,)
        Boolean mask of input edges used to fit the graph.
    imputed_edges_ : list
        Input index labels whose missing costs were imputed.
    dropped_edges_ : list
        Input index labels excluded by ``missing_cost="drop"``.
    """

    def __init__(
        self,
        *,
        backend: str = "mds",
        cost: str = "travel_cost",
        missing_cost: str | Callable[[gpd.GeoDataFrame, np.ndarray], Any] = "error",
        fallback_speed: float = 8.0,
        source: str | None = "source",
        target: str | None = "target",
        scale: str | float = "auto",
        geo_weight: float = 0.1,
        geo_anchor: str = "rigid",
        spatial_weight: str = "uniform",
        spatial_bandwidth: float | None = None,
        directed: bool = False,
        directed_policy: str = "mean",
        auto_project: bool = True,
        n_neighbors: int = 8,
        displacement_power: float = 2.0,
        node_precision: int = 9,
        max_iter: int = 300,
        tol: float = 1e-6,
        n_components: int = 2,
    ) -> None:
        self.backend = backend
        self.cost = cost
        self.missing_cost = missing_cost
        self.fallback_speed = fallback_speed
        self.source = source
        self.target = target
        self.scale = scale
        self.geo_weight = geo_weight
        self.geo_anchor = geo_anchor
        self.spatial_weight = spatial_weight
        self.spatial_bandwidth = spatial_bandwidth
        self.directed = directed
        self.directed_policy = directed_policy
        self.auto_project = auto_project
        self.n_neighbors = n_neighbors
        self.displacement_power = displacement_power
        self.node_precision = node_precision
        self.max_iter = max_iter
        self.tol = tol
        self.n_components = n_components

    def fit(self, X: gpd.GeoDataFrame, y: Any = None):
        """Fit the graph embedding from edge geometries and travel costs."""
        self._validate_hyperparameters()
        working, working_crs = prepare_working_edges(X, auto_project=self.auto_project)
        costs, edge_mask, imputed, dropped = self._prepare_costs(X, working, y)
        fit_working = working.loc[edge_mask].copy()
        graph = extract_graph(
            fit_working,
            source=self.source,
            target=self.target,
            node_precision=self.node_precision,
        )
        graph_distances = shortest_path_distances(
            len(graph.node_ids),
            graph.edge_indices,
            costs[edge_mask],
            directed=self.directed,
            directed_policy=self.directed_policy,
        )
        result = embed_graph_distances(
            graph_distances,
            graph.coordinates,
            backend=self.backend,
            n_components=self.n_components,
            scale=self.scale,
            geo_weight=self.geo_weight,
            spatial_weight=self.spatial_weight,
            spatial_bandwidth=self.spatial_bandwidth,
            max_iter=self.max_iter,
            tol=self.tol,
            anchor=self.geo_anchor,
        )

        self.node_ids_ = graph.node_ids
        self.geographic_coordinates_ = graph.coordinates
        self.embedding_ = result.coordinates
        self.displacement_ = self.embedding_ - self.geographic_coordinates_
        self.graph_distances_ = graph_distances
        self.scale_ = result.scale
        self.stress_ = result.stress
        self.normalized_stress_ = result.normalized_stress
        self.n_iter_ = result.n_iter
        self.costs_ = costs
        self.edge_mask_ = edge_mask
        self.imputed_edges_ = list(X.index[imputed])
        self.dropped_edges_ = list(X.index[dropped])
        self.n_edges_in_ = len(X)
        self.n_edges_used_ = int(edge_mask.sum())
        self.working_crs_ = working_crs
        self.input_crs_ = X.crs
        self.n_features_in_ = len(X.columns)
        if all(isinstance(column, str) for column in X.columns):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self._displacement_transform = make_displacement_transform(
            self.geographic_coordinates_,
            self.embedding_,
            n_neighbors=self.n_neighbors,
            power=self.displacement_power,
        )
        return self

    def transform(self, X: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Apply the fitted smooth displacement field to line geometries."""
        check_is_fitted(self, "embedding_")
        working = self._to_working_crs(X)
        transformed = working.copy()
        transformed.geometry = working.geometry.map(
            lambda geometry: deform_geometry(geometry, self._displacement_transform)
        )
        if X.crs is not None and transformed.crs != X.crs:
            transformed = transformed.to_crs(X.crs)
        return transformed

    def get_nodes(self, crs: Any = None) -> gpd.GeoDataFrame:
        """Return fitted deformed nodes as a GeoDataFrame.

        By default nodes use the input CRS. Pass a CRS explicitly to override
        that behavior; pass ``working_crs_`` to inspect optimizer coordinates.
        """
        check_is_fitted(self, "embedding_")
        nodes = gpd.GeoDataFrame(
            {"node_id": self.node_ids_},
            geometry=[Point(float(x), float(y)) for x, y in self.embedding_],
            crs=self.working_crs_,
        )
        destination = self.input_crs_ if crs is None else crs
        if destination is not None and nodes.crs != destination:
            nodes = nodes.to_crs(destination)
        return nodes

    def score(self, X: gpd.GeoDataFrame | None = None, y: Any = None) -> float:
        """Return negative normalized stress (higher is better)."""
        check_is_fitted(self, "embedding_")
        return -float(self.normalized_stress_)

    def fit_sparse(
        self,
        nodes: gpd.GeoDataFrame,
        edges: gpd.GeoDataFrame,
        observations: Any,
        *,
        node_id: str = "node_id",
        observation_source: str = "source",
        observation_target: str = "target",
        observation_value: str = "value",
        observation_weight: str = "weight",
        edge_length: str = "length",
        edge_weight: float = 1.0,
        displacement_smooth_weight: float = 0.0,
    ):
        """Fit all nodes from sparse pairwise constraints and graph regularisation.

        ``observations`` is a pandas-like table with generic pairwise values;
        absent rows are missing measurements, not values to be imputed.  Road
        edges are added as baseline-distance constraints so every connected
        network node remains part of the fitted geometry. A positive
        ``displacement_smooth_weight`` additionally penalizes differences in
        neighbouring node displacement vectors.
        """
        self._validate_hyperparameters()
        if node_id not in nodes or nodes.geometry.isna().any():
            raise ValueError("nodes must contain non-empty node_id and geometry")
        working_nodes = nodes.copy()
        working_crs = working_nodes.crs
        if working_crs is not None and working_crs.is_geographic:
            if not self.auto_project:
                raise ValueError("A geographic node CRS requires auto_project=True")
            working_crs = working_nodes.estimate_utm_crs()
            if working_crs is None:
                raise ValueError("Could not estimate a metric CRS for nodes")
            working_nodes = working_nodes.to_crs(working_crs)
        ids = nodes[node_id].to_numpy()
        if len(set(ids)) != len(ids):
            raise ValueError("node_id values must be unique")
        lookup = {value: index for index, value in enumerate(ids)}
        coordinates = np.column_stack(
            [working_nodes.geometry.x, working_nodes.geometry.y]
        )
        required_edges = {self.source or "source", self.target or "target", edge_length}
        if not required_edges.issubset(edges.columns):
            raise ValueError(
                "edges must contain source, target, and baseline length columns"
            )
        required_observations = {
            observation_source,
            observation_target,
            observation_value,
        }
        if not required_observations.issubset(observations.columns):
            raise ValueError(
                "observations must contain source, target, and value columns"
            )

        def indexed(frame, source, target):
            try:
                return np.asarray(
                    [
                        (lookup[a], lookup[b])
                        for a, b in zip(frame[source], frame[target], strict=True)
                    ],
                    dtype=int,
                )
            except KeyError as exc:
                raise ValueError("pairs reference a node absent from nodes") from exc

        edge_pairs = indexed(edges, self.source or "source", self.target or "target")
        smooth_edge_pairs = np.sort(edge_pairs, axis=1)
        smooth_edge_pairs = np.unique(
            smooth_edge_pairs[smooth_edge_pairs[:, 0] != smooth_edge_pairs[:, 1]],
            axis=0,
        )
        edge_values = np.asarray(edges[edge_length], dtype=float)
        observation_pairs = indexed(
            observations, observation_source, observation_target
        )
        observation_values = np.asarray(observations[observation_value], dtype=float)
        observation_weights = (
            np.asarray(observations[observation_weight], dtype=float)
            if observation_weight in observations
            else np.ones(len(observations))
        )
        if not np.isfinite(edge_weight) or edge_weight <= 0:
            raise ValueError("edge_weight must be finite and positive")
        if (
            not np.isfinite(displacement_smooth_weight)
            or displacement_smooth_weight < 0
        ):
            raise ValueError(
                "displacement_smooth_weight must be finite and non-negative"
            )
        pairs = np.vstack([edge_pairs, observation_pairs])
        values = np.concatenate([edge_values, observation_values])
        weights = np.concatenate(
            [np.full(len(edges), edge_weight), observation_weights]
        )
        valid = (
            np.isfinite(values)
            & (values > 0)
            & np.isfinite(weights)
            & (weights > 0)
            & (pairs[:, 0] != pairs[:, 1])
        )
        if not valid.any():
            raise ValueError("No valid sparse constraints remain")
        embedding, n_iter, stress = sparse_spatial_smacof(
            len(ids),
            pairs[valid],
            values[valid],
            coordinates,
            weights=weights[valid],
            coordinate_weight=float(self.geo_weight),
            smooth_pairs=smooth_edge_pairs,
            smooth_weight=float(displacement_smooth_weight),
            anchor=self.geo_anchor,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.node_ids_ = ids
        self.geographic_coordinates_ = coordinates
        self.embedding_ = embedding
        self.displacement_ = embedding - coordinates
        self.stress_ = stress
        self.normalized_stress_ = stress / max(
            float(np.sum(weights[valid] * values[valid] ** 2)), 1e-12
        )
        self.n_iter_ = n_iter
        self.working_crs_ = working_crs
        self.input_crs_ = nodes.crs
        self.sparse_pairs_ = pairs[valid]
        self.sparse_values_ = values[valid]
        self.sparse_weights_ = weights[valid]
        self.n_observations_ = len(observation_pairs)
        self.n_edges_used_ = len(edge_pairs)
        self.edge_weight_ = float(edge_weight)
        self.displacement_smooth_weight_ = float(displacement_smooth_weight)
        self._displacement_transform = make_displacement_transform(
            coordinates,
            embedding,
            n_neighbors=self.n_neighbors,
            power=self.displacement_power,
        )
        return self

    def _prepare_costs(
        self,
        X: gpd.GeoDataFrame,
        working: gpd.GeoDataFrame,
        y: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if y is None:
            if self.cost not in X.columns:
                raise ValueError(
                    f"Cost column {self.cost!r} is missing; pass y to fit or set cost="
                )
            values = X[self.cost].to_numpy()
        else:
            values = np.asarray(y)
        costs = np.asarray(values, dtype=float).reshape(-1)
        if len(costs) != len(X):
            raise ValueError(f"Expected {len(X)} travel costs, received {len(costs)}")
        costs = costs.copy()
        missing = ~np.isfinite(costs)
        dropped = np.zeros(len(costs), dtype=bool)
        imputed = np.zeros(len(costs), dtype=bool)

        if np.any(missing):
            if callable(self.missing_cost):
                resolved = np.asarray(
                    self.missing_cost(X.copy(), costs.copy()), dtype=float
                ).reshape(-1)
                if len(resolved) != len(X):
                    raise ValueError(
                        "missing_cost callable must return one cost per input edge"
                    )
                costs = resolved
                imputed = missing & np.isfinite(costs)
            elif self.missing_cost == "error":
                labels = list(X.index[missing])
                raise ValueError(
                    f"Missing travel costs at edge indices {labels!r}; set "
                    "missing_cost to 'drop', 'length', 'neighbor', or a callable"
                )
            elif self.missing_cost == "drop":
                dropped = missing.copy()
            elif self.missing_cost == "length":
                lengths = working.geometry.length.to_numpy(dtype=float)
                costs[missing] = lengths[missing] / float(self.fallback_speed)
                imputed = missing.copy()
            elif self.missing_cost == "neighbor":
                finite = np.isfinite(costs)
                if not np.any(finite):
                    raise ValueError(
                        "missing_cost='neighbor' requires at least one finite "
                        "travel cost"
                    )
                topology = extract_graph(
                    working,
                    source=self.source,
                    target=self.target,
                    node_precision=self.node_precision,
                ).edge_indices
                for position in np.flatnonzero(missing):
                    endpoints = topology[position]
                    adjacent = finite & np.any(
                        topology[:, :, None] == endpoints[None, None, :], axis=(1, 2)
                    )
                    if not np.any(adjacent):
                        raise ValueError(
                            "No observed first-order edge is available to impute "
                            f"edge index {X.index[position]!r}"
                        )
                    costs[position] = float(np.mean(costs[adjacent]))
                imputed = missing.copy()
            else:
                raise ValueError(
                    "missing_cost must be one of {'error', 'drop', 'length', "
                    "'neighbor'} or a callable"
                )

        edge_mask = ~dropped
        if not np.any(edge_mask):
            raise ValueError("Missing-cost handling removed every edge")
        used = costs[edge_mask]
        if not np.isfinite(used).all() or np.any(used <= 0):
            raise ValueError(
                "Resolved travel costs must all be positive finite numbers"
            )
        return costs, edge_mask, imputed, dropped

    def _to_working_crs(self, X: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        working, _ = prepare_working_edges(X, auto_project=self.auto_project)
        if self.working_crs_ is None:
            if working.crs is not None:
                raise ValueError("X has a CRS but the fitted data did not")
            return working
        if working.crs is None:
            raise ValueError("X must have a CRS because the fitted data had one")
        if working.crs != self.working_crs_:
            working = working.to_crs(self.working_crs_)
        return working

    def _validate_hyperparameters(self) -> None:
        if self.backend not in {"mds", "isomap"}:
            raise ValueError("backend must be one of {'mds', 'isomap'}")
        if not callable(self.missing_cost) and self.missing_cost not in {
            "error",
            "drop",
            "length",
            "neighbor",
        }:
            raise ValueError(
                "missing_cost must be one of {'error', 'drop', 'length', "
                "'neighbor'} or a callable"
            )
        if not np.isfinite(self.fallback_speed) or self.fallback_speed <= 0:
            raise ValueError("fallback_speed must be a positive finite value")
        if not np.isfinite(self.geo_weight) or self.geo_weight < 0:
            raise ValueError("geo_weight must be a non-negative finite value")
        if self.geo_anchor not in {"rigid", "similarity"}:
            raise ValueError("geo_anchor must be one of {'rigid', 'similarity'}")
        if self.spatial_weight not in {"uniform", "gaussian", "inverse"}:
            raise ValueError(
                "spatial_weight must be one of {'uniform', 'gaussian', 'inverse'}"
            )
        if self.directed_policy not in {"mean", "min", "max"}:
            raise ValueError("directed_policy must be one of {'mean', 'min', 'max'}")
        if not isinstance(self.max_iter, int) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("tol must be a non-negative finite value")
        if not isinstance(self.node_precision, int) or self.node_precision < 0:
            raise ValueError("node_precision must be a non-negative integer")
