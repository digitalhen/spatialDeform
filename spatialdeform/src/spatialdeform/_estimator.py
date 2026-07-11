"""Scikit-learn-compatible estimator for deforming cost-weighted networks."""

from __future__ import annotations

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
    missing_cost : {"error", "drop", "length", "median"} or callable, default="error"
        Policy for NaN or infinite edge costs. A callable receives ``(X,
        costs)`` and must return one resolved value per input edge.
    fallback_speed : float, default=8.0
        Working-CRS distance units per cost unit used by
        ``missing_cost="length"``. For a metric CRS and costs in seconds this
        is metres per second.
    impute_by : str or None, default=None
        Optional column used for groupwise median imputation. Groups without a
        finite value fall back to the global median.
    source, target : str or None
        Edge endpoint identifier columns. When absent, rounded geometry
        endpoints define node identity.
    scale : "auto" or float, default="auto"
        Conversion from cost units to working-CRS units. Reuse a fitted
        ``scale_`` across scenarios to retain contraction/expansion magnitude.
    geo_weight : float, default=0.1
        Strength of preservation of the original node coordinates.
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
        impute_by: str | None = None,
        source: str | None = "source",
        target: str | None = "target",
        scale: str | float = "auto",
        geo_weight: float = 0.1,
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
        self.impute_by = impute_by
        self.source = source
        self.target = target
        self.scale = scale
        self.geo_weight = geo_weight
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
                    "missing_cost to 'drop', 'length', 'median', or a callable"
                )
            elif self.missing_cost == "drop":
                dropped = missing.copy()
            elif self.missing_cost == "length":
                lengths = working.geometry.length.to_numpy(dtype=float)
                costs[missing] = lengths[missing] / float(self.fallback_speed)
                imputed = missing.copy()
            elif self.missing_cost == "median":
                finite = np.isfinite(costs)
                if not np.any(finite):
                    raise ValueError(
                        "missing_cost='median' requires at least one finite travel cost"
                    )
                global_median = float(np.median(costs[finite]))
                if self.impute_by is None:
                    costs[missing] = global_median
                else:
                    if self.impute_by not in X.columns:
                        raise ValueError(
                            f"Imputation group column {self.impute_by!r} is missing"
                        )
                    groups = X[self.impute_by].to_numpy()
                    for position in np.flatnonzero(missing):
                        group_mask = (groups == groups[position]) & finite
                        costs[position] = (
                            float(np.median(costs[group_mask]))
                            if np.any(group_mask)
                            else global_median
                        )
                imputed = missing.copy()
            else:
                raise ValueError(
                    "missing_cost must be one of {'error', 'drop', 'length', "
                    "'median'} or a callable"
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
            "median",
        }:
            raise ValueError(
                "missing_cost must be one of {'error', 'drop', 'length', "
                "'median'} or a callable"
            )
        if not np.isfinite(self.fallback_speed) or self.fallback_speed <= 0:
            raise ValueError("fallback_speed must be a positive finite value")
        if not np.isfinite(self.geo_weight) or self.geo_weight < 0:
            raise ValueError("geo_weight must be a non-negative finite value")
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
