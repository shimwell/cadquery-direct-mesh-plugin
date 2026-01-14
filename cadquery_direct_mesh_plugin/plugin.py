from OCP.TopLoc import TopLoc_Location
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP import GCPnts, BRepAdaptor
from OCP.TopAbs import TopAbs_REVERSED, TopAbs_IN
from OCP.gp import gp_Pnt, gp_Vec
import cadquery as cq
from concurrent.futures import ThreadPoolExecutor
import os


def _process_single_solid(
    solid,
    solid_loc,
    tolerance,
    angular_tolerance,
    scale_factor,
    include_brep_edges,
    include_brep_vertices,
    parallel,
    imprint,
):
    """
    Process a single solid and return its mesh data.
    This function is called by worker threads.
    """
    # Local vertices and vertex map for this solid
    local_vertices = []
    local_vertex_map = {}
    face_triangles = {}
    face_idx = 0  # Local face indexing

    # Perform the tessellation
    BRepMesh_IncrementalMesh(
        solid.wrapped, tolerance, False, angular_tolerance, parallel
    )

    # Walk through all the faces
    for face in solid.Faces():
        # Figure out if the face has a reversed orientation
        is_reversed = False
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            is_reversed = True

        # Location information of the face
        loc = TopLoc_Location()

        # Retrieve the triangulation
        face_mesh = BRep_Tool.Triangulation_s(face.wrapped, loc)

        # If this is not an imprinted assembly, override the location
        if not imprint:
            loc = solid_loc.wrapped

        # Save the transformation
        Trsf = loc.Transformation()

        # Pre-process all vertices from the face mesh
        face_vertices = {}
        for node_idx in range(1, face_mesh.NbNodes() + 1):
            node = face_mesh.Node(node_idx)
            v_trsf = node.Transformed(Trsf)
            vertex_coords = (
                v_trsf.X() * scale_factor,
                v_trsf.Y() * scale_factor,
                v_trsf.Z() * scale_factor,
            )

            # Use local vertex map for this solid
            if vertex_coords in local_vertex_map:
                face_vertices[node_idx] = local_vertex_map[vertex_coords]
            else:
                global_vertex_idx = len(local_vertices)
                local_vertices.append(vertex_coords)
                local_vertex_map[vertex_coords] = global_vertex_idx
                face_vertices[node_idx] = global_vertex_idx

        # Step through the triangles of the face
        cur_triangles = []
        for i in range(1, face_mesh.NbTriangles() + 1):
            cur_tri = face_mesh.Triangle(i)
            idx_1, idx_2, idx_3 = cur_tri.Get()

            # Look up pre-processed vertex indices
            if is_reversed:
                triangle_vertex_indices = [
                    face_vertices[idx_1],
                    face_vertices[idx_3],
                    face_vertices[idx_2],
                ]
            else:
                triangle_vertex_indices = [
                    face_vertices[idx_1],
                    face_vertices[idx_2],
                    face_vertices[idx_3],
                ]

            cur_triangles.append(triangle_vertex_indices)

        # Save triangles for this face
        face_triangles[face_idx] = cur_triangles
        face_idx += 1

    # Process edges if requested
    current_segments = []
    if include_brep_edges:
        loc = TopLoc_Location()
        if not imprint:
            loc = solid_loc.wrapped

        Trsf = loc.Transformation()

        for edge in solid.edges():
            gt = edge.geomType()

            if gt == "LINE":
                start = edge.startPoint().toPnt()
                end = edge.endPoint().toPnt()

                start_trsf = start.Transformed(Trsf)
                located_start = (start_trsf.X(), start_trsf.Y(), start_trsf.Z())
                end_trsf = end.Transformed(Trsf)
                located_end = (end_trsf.X(), end_trsf.Y(), end_trsf.Z())

                current_segments.append([located_start, located_end])
            elif gt in ("CIRCLE", "ARC", "SPLINE", "BSPLINE", "ELLIPSE"):
                disc = GCPnts.GCPnts_TangentialDeflection(
                    BRepAdaptor.BRepAdaptor_Curve(edge.wrapped),
                    tolerance,
                    angular_tolerance,
                )

                if disc.NbPoints() > 1:
                    for i in range(2, disc.NbPoints() + 1):
                        p_0 = disc.Value(i - 1)
                        p_1 = disc.Value(i)

                        p_0_trsf = p_0.Transformed(Trsf)
                        located_p_0 = (p_0_trsf.X(), p_0_trsf.Y(), p_0_trsf.Z())
                        p_1_trsf = p_1.Transformed(Trsf)
                        located_p_1 = (p_1_trsf.X(), p_1_trsf.Y(), p_1_trsf.Z())

                        current_segments.append([located_p_0, located_p_1])

    # Process vertices if requested
    current_vertices = []
    if include_brep_vertices:
        loc = TopLoc_Location()
        if not imprint:
            loc = solid_loc.wrapped

        Trsf = loc.Transformation()

        for vertex in solid.vertices():
            p = BRep_Tool.Pnt_s(vertex.wrapped)
            p_trsf = p.Transformed(Trsf)
            located_p = (p_trsf.X(), p_trsf.Y(), p_trsf.Z())
            current_vertices.append(located_p)

    return {
        "vertices": local_vertices,
        "face_triangles": face_triangles,
        "edge_segments": current_segments,
        "brep_vertices": current_vertices,
    }


def to_mesh(
    self,
    imprint=True,
    tolerance=0.1,
    angular_tolerance=0.1,
    scale_factor=1.0,
    include_brep_edges=False,
    include_brep_vertices=False,
    parallel: bool = True,
    max_workers=None,
):
    """
    Converts an assembly to a custom mesh format defined by the CadQuery team.

    :param imprint: Whether or not the assembly should be imprinted
    :param tolerance: Tessellation tolerance for mesh generation
    :param angular_tolerance: Angular tolerance for tessellation
    :param include_brep_edges: Whether to include BRep edge segments
    :param include_brep_vertices: Whether to include BRep vertices
    :param parallel: If True, OCCT will use parallel processing to mesh individual solids. Default is True.
    :param max_workers: Maximum number of worker threads to use for processing multiple solids in parallel.
                        None (default) uses os.cpu_count(). Set to 1 for sequential processing (lowest RAM usage).
    """

    # To keep track of the vertices and triangles in the mesh
    vertices = []
    vertex_map = {}
    solids = []
    solid_face_triangle = {}
    imprinted_assembly = None
    imprinted_solids_with_orginal_ids = None
    solid_colors = []
    solid_locs = []
    solid_brep_edge_segments = []
    solid_brep_vertices = []

    # Imprinted assemblies end up being compounds, whereas you have to step through each of the
    # parts in an assembly and extract the solids.
    if imprint:
        # Imprint the assembly and process it as a compound
        (
            imprinted_assembly,
            imprinted_solids_with_orginal_ids,
        ) = cq.occ_impl.assembly.imprint(self)

        # Extract the solids from the imprinted assembly because we should not mesh the compound
        for solid in imprinted_assembly.Solids():
            solids.append(solid)
            # Keep track of the colors and location of each of the solids
            solid_colors.append((0.5, 0.5, 0.5, 1.0))
            solid_locs.append(cq.Location())
    else:
        # Step through every child in the assembly and save their solids
        for child in self.children:
            # Make sure we end up with a base shape
            obj = child.obj
            if isinstance(obj, cq.Workplane):
                val = obj.val()
                if isinstance(val, cq.Solid) or isinstance(val, cq.Compound):
                    solids.append(val)
            elif isinstance(obj, cq.Solid):
                solids.append(obj)
            elif isinstance(obj, cq.Compound):
                solids.append(obj)
            else:
                continue

            # Use the color set for the assembly component, or use a default color
            if child.color:
                solid_colors.append(child.color.toTuple())
            else:
                solid_colors.append((0.5, 0.5, 0.5, 1.0))

            # Keep track of the location of each of the solids
            solid_locs.append(child.loc)

    # Determine worker count for parallel processing
    if max_workers is None:
        max_workers = os.cpu_count()

    # Process solids in parallel or sequentially based on max_workers
    if max_workers == 1:
        # Sequential processing (original behavior)
        solid_results = []
        for i, solid in enumerate(solids):
            result = _process_single_solid(
                solid,
                solid_locs[i] if i < len(solid_locs) else cq.Location(),
                tolerance,
                angular_tolerance,
                scale_factor,
                include_brep_edges,
                include_brep_vertices,
                parallel,
                imprint,
            )
            solid_results.append(result)
    else:
        # Parallel processing using ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            for i, solid in enumerate(solids):
                future = executor.submit(
                    _process_single_solid,
                    solid,
                    solid_locs[i] if i < len(solid_locs) else cq.Location(),
                    tolerance,
                    angular_tolerance,
                    scale_factor,
                    include_brep_edges,
                    include_brep_vertices,
                    parallel,
                    imprint,
                )
                futures.append(future)

            # Collect results as they complete
            solid_results = [future.result() for future in futures]

    # Merge results from all solids and deduplicate vertices
    solid_idx = 1  # We start at 1 to mimic gmsh
    face_idx = 1  # We start at id of 1 to mimic gmsh

    for solid_result in solid_results:
        # Map local vertex indices to global vertex indices
        local_to_global = {}

        for local_idx, vertex_coords in enumerate(solid_result["vertices"]):
            if vertex_coords in vertex_map:
                # This vertex already exists globally (shared vertex)
                local_to_global[local_idx] = vertex_map[vertex_coords]
            else:
                # New vertex - add to global list
                global_idx = len(vertices)
                vertices.append(vertex_coords)
                vertex_map[vertex_coords] = global_idx
                local_to_global[local_idx] = global_idx

        # Remap triangle vertex indices from local to global
        face_triangles = {}
        for local_face_idx, triangles in solid_result["face_triangles"].items():
            remapped_triangles = []
            for triangle in triangles:
                remapped_triangle = [
                    local_to_global[triangle[0]],
                    local_to_global[triangle[1]],
                    local_to_global[triangle[2]],
                ]
                remapped_triangles.append(remapped_triangle)
            face_triangles[face_idx] = remapped_triangles
            face_idx += 1

        solid_face_triangle[solid_idx] = face_triangles

        # Store edge segments and vertices
        solid_brep_edge_segments.append(solid_result["edge_segments"])
        solid_brep_vertices.append(solid_result["brep_vertices"])

        solid_idx += 1

    return {
        "vertices": vertices,
        "solid_face_triangle_vertex_map": solid_face_triangle,
        "solid_colors": solid_colors,
        "solid_brep_edge_segments": solid_brep_edge_segments,
        "solid_brep_vertices": solid_brep_vertices,
        "imprinted_assembly": imprinted_assembly,
        "imprinted_solids_with_orginal_ids": imprinted_solids_with_orginal_ids,
    }


# Patch the function(s) into the Workplane class
cq.Assembly.toMesh = to_mesh
