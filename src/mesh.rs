//! Low-poly mesh backend

use std::f32::consts::{FRAC_1_SQRT_2, TAU};

use ahash::HashMap;
use glam::{Quat, Vec3, vec3};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    prelude::ShrubberyGenerator,
    value_or_range::ValueOrRangeF32,
    voxel::{ArmLayer, LeafDecoration, Shape, VoxelId, conifer_whorl_layers, star_leaf_layers},
};

const EPSILON: f32 = 0.0001;
/// Mixed into leaf seeds so vertex jitter doesn't share a stream with colours.
const JITTER_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Tuning knobs for [`ShrubberyGenerator::meshify`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LowPolySettings {
    /// Sides of each branch prism. 3 = triangular, 5–6 reads as round-ish.
    pub branch_sides: u32,
    /// Smallest branch radius, so thin twigs don't collapse to slivers.
    pub min_branch_radius: f32,
    /// Radius multiplier at a branch tip that has no children.
    /// Branch ends are domed, so a tip extends past its node by its radius.
    pub branch_tip_taper: f32,
    /// Icosphere subdivisions for sphere leaves: 0 = 20 faces, 1 = 80, 2 = 320.
    pub leaf_subdivisions: u32,
    /// Random radial jitter of sphere-leaf vertices, as a fraction of the radius.
    pub leaf_jitter: f32,
    /// Scales sphere-leaf radii. Faces sit inside the sphere, so >1 compensates.
    pub leaf_radius_scale: f32,
    /// Segments along each star/whorl arm. More segments = smoother droop curve.
    pub arm_segments: u32,
    /// Arm slab thickness per voxel layer of the shape's `thickness`.
    pub arm_thickness_scale: f32,
    /// Smallest arm half-width, so sharp arms end in a thin tip rather than a point.
    pub min_arm_half_width: f32,
}

impl Default for LowPolySettings {
    fn default() -> Self {
        Self {
            branch_sides: 6,
            min_branch_radius: 0.2,
            branch_tip_taper: 0.5,
            leaf_subdivisions: 1,
            leaf_jitter: 0.15,
            leaf_radius_scale: 1.05,
            arm_segments: 3,
            arm_thickness_scale: 0.5,
            min_arm_half_width: 0.15,
        }
    }
}

/// Flat-shaded triangle list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LowPolyMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub voxel_ids: Vec<VoxelId>,
}

impl LowPolyMesh {
    pub fn triangle_count(&self) -> usize {
        self.positions.len() / 3
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn push_triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, outward: Vec3, id: VoxelId) {
        let normal = (b - a).cross(c - a);
        let len = normal.length();
        if len < EPSILON {
            return;
        }
        let mut normal = normal / len;
        let (b, c) = if normal.dot(outward) < 0.0 {
            normal = -normal;
            (c, b)
        } else {
            (b, c)
        };
        self.positions.extend([a, b, c]);
        self.normals.extend([normal; 3]);
        self.voxel_ids.extend([id; 3]);
    }

    pub fn push_quad(&mut self, [a, b, c, d]: [Vec3; 4], outward: Vec3, id: VoxelId) {
        self.push_triangle(a, b, c, outward, id);
        self.push_triangle(a, c, d, outward, id);
    }

    pub fn append(&mut self, other: &LowPolyMesh) {
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.voxel_ids.extend_from_slice(&other.voxel_ids);
    }
}

impl ShrubberyGenerator {
    /// Build a low-poly mesh of the generated branches and shapes.
    ///
    /// Unlike [`voxelize`](Self::voxelize) this doesn't consume the generator's
    /// RNG, so it can be called any number of times.
    pub fn meshify(&self, settings: &LowPolySettings) -> LowPolyMesh {
        let mut rng = self.rng.clone();
        let mut mesh = LowPolyMesh::default();
        mesh_branches(self, settings, &mut rng, &mut mesh);
        mesh_shapes(self, settings, &mut rng, &mut mesh);
        mesh
    }
}

fn mesh_branches(
    generator: &ShrubberyGenerator,
    settings: &LowPolySettings,
    rng: &mut ChaCha8Rng,
    mesh: &mut LowPolyMesh,
) {
    let branches = &generator.branches;
    let mut child_radius: Vec<Option<f32>> = vec![None; branches.len()];
    
    for branch in branches {
        if let Some(parent) = branch.parent_index {
            let r = child_radius[parent].get_or_insert(0.0);
            *r = r.max(branch.thickness);
        }
    }

    let sides = settings.branch_sides.max(3);
    for (branch_index, branch) in branches.iter().enumerate() {
        let Some(parent_index) = branch.parent_index else {
            continue;
        };
        
        let Some(decoration) = branch
            .decoration_group
            .and_then(|group| generator.branch_decorations.get(group))
            .and_then(|selector| selector.get_leaf_decoration(rng))
        else {
            continue;
        };

        let parent = &branches[parent_index];
        
        let seg = branch.pos - parent.pos;
        let seg_len = seg.length();
        if seg_len < EPSILON {
            continue;
        }
        
        let dir = seg / seg_len;

        let min_r = settings.min_branch_radius;
        let start_r = branch.thickness.max(min_r);
        let end_r = child_radius[branch_index]
            .unwrap_or(branch.thickness * settings.branch_tip_taper)
            .max(min_r);
        
        let start = parent.pos;
        let end = branch.pos;

        let pad = Vec3::splat(branch.thickness + 1.0);
        let bounds_min = (parent.pos.min(end) - pad).floor();
        let bounds_max = (parent.pos.max(end) + pad).ceil();
        
        let iteration_percent =
            (branch.iteration as f32 / branch.iteration_total as f32).clamp(0.0, 1.0);
        
        let pick = |sample: Vec3| {
            let mut rng = ChaCha8Rng::seed_from_u64(branch_index as u64 + generator.seed);
            decoration.get_voxel_id(&mut rng, sample, bounds_min, bounds_max, iteration_percent)
        };

        let (u, v) = perpendicular_basis(dir);
        let ring = |center: Vec3, radius: f32| -> Vec<Vec3> {
            (0..sides)
                .map(|i| {
                    let a = TAU * i as f32 / sides as f32;
                    center + (u * a.cos() + v * a.sin()) * radius
                })
                .collect()
        };
        
        let bottom = ring(start, start_r);
        let top = ring(end, end_r);

        let dome = |center: Vec3, radius: f32, out: Vec3| {
            let k = FRAC_1_SQRT_2;
            (
                ring(center + out * radius * k, radius * k),
                center + out * radius,
            )
        };
        
        let (start_mid, start_apex) = dome(start, start_r, -dir);
        let (end_mid, end_apex) = dome(end, end_r, dir);

        for (a, b) in [(&bottom, &top), (&bottom, &start_mid), (&top, &end_mid)] {
            for i in 0..sides as usize {
                let j = (i + 1) % sides as usize;
                let quad = [a[i], a[j], b[j], b[i]];
                let centroid = (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25;
                let axis_point = start + dir * (centroid - start).dot(dir);
                mesh.push_quad(quad, centroid - axis_point, pick(centroid));
            }
        }
        
        for (ring, apex, center) in [(&start_mid, start_apex, start), (&end_mid, end_apex, end)] {
            for i in 0..sides as usize {
                let j = (i + 1) % sides as usize;
                let centroid = (ring[i] + ring[j] + apex) / 3.0;
                mesh.push_triangle(apex, ring[i], ring[j], centroid - center, pick(centroid));
            }
        }
    }
}

fn perpendicular_basis(dir: Vec3) -> (Vec3, Vec3) {
    let reference = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let u = reference.cross(dir).normalize();
    let v = dir.cross(u);
    (u, v)
}

fn mesh_shapes(
    generator: &ShrubberyGenerator,
    settings: &LowPolySettings,
    rng: &mut ChaCha8Rng,
    mesh: &mut LowPolyMesh,
) {
    for (leaf_index, (shape, selector)) in generator.leaf_groups.iter().enumerate() {
        let Some(decoration) = selector.get_leaf_decoration(rng) else {
            continue;
        };
        
        match shape {
            Shape::Sphere { radius } => {
                mesh_sphere_leaves(generator, settings, leaf_index, decoration, radius, mesh);
            }
            Shape::ConiferWhorl(whorl) => {
                for layer in conifer_whorl_layers(generator, leaf_index, whorl) {
                    mesh_star_arms(layer, settings, decoration, mesh);
                }
            }
            Shape::StarLeaf(star) => {
                for layer in star_leaf_layers(generator, leaf_index, star) {
                    mesh_star_arms(layer, settings, decoration, mesh);
                }
            }
        }
    }
}

fn mesh_sphere_leaves(
    generator: &ShrubberyGenerator,
    settings: &LowPolySettings,
    leaf_index: usize,
    decoration: &LeafDecoration,
    radius: &ValueOrRangeF32,
    mesh: &mut LowPolyMesh,
) {
    let (unit_vertices, faces) = icosphere(settings.leaf_subdivisions);
    let jitter = settings.leaf_jitter.clamp(0.0, 0.9);

    for (branch_index, branch) in generator
        .branches
        .iter()
        .enumerate()
        .filter(|(_, b)| b.leaf_group == Some(leaf_index))
    {
        let seed = branch_index as u64 + generator.seed;
        
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let r = radius.get(&mut rng);
        if r < EPSILON {
            continue;
        }
        
        let iteration_percent = branch.iteration as f32 / branch.iteration_total as f32;
        let bounds_min = branch.pos - Vec3::splat(r);
        let bounds_max = branch.pos + Vec3::splat(r);

        let mut jitter_rng = ChaCha8Rng::seed_from_u64(seed ^ JITTER_SEED_SALT);
        let rotation = Quat::from_euler(
            glam::EulerRot::YXZ,
            jitter_rng.random_range(0.0..TAU),
            jitter_rng.random_range(0.0..TAU),
            jitter_rng.random_range(0.0..TAU),
        );
        
        let scaled_r = r * settings.leaf_radius_scale;
        let vertices: Vec<Vec3> = unit_vertices
            .iter()
            .map(|&p| {
                let wobble = if jitter > 0.0 {
                    1.0 + jitter_rng.random_range(-jitter..=jitter)
                } else {
                    1.0
                };
                branch.pos + rotation * p * scaled_r * wobble
            })
            .collect();

        for [a, b, c] in &faces {
            let (a, b, c) = (
                vertices[*a as usize],
                vertices[*b as usize],
                vertices[*c as usize],
            );
            
            let centroid = (a + b + c) / 3.0;
            let id = decoration.get_voxel_id(
                &mut rng,
                centroid,
                bounds_min,
                bounds_max,
                iteration_percent,
            );
            
            mesh.push_triangle(a, b, c, centroid - branch.pos, id);
        }
    }
}

/// Unit icosphere as shared vertices + triangle indices.
fn icosphere(subdivisions: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0_f32.sqrt()) / 2.0;
    let mut vertices: Vec<Vec3> = [
        vec3(-1.0, t, 0.0),
        vec3(1.0, t, 0.0),
        vec3(-1.0, -t, 0.0),
        vec3(1.0, -t, 0.0),
        vec3(0.0, -1.0, t),
        vec3(0.0, 1.0, t),
        vec3(0.0, -1.0, -t),
        vec3(0.0, 1.0, -t),
        vec3(t, 0.0, -1.0),
        vec3(t, 0.0, 1.0),
        vec3(-t, 0.0, -1.0),
        vec3(-t, 0.0, 1.0),
    ]
    .into_iter()
    .map(Vec3::normalize)
    .collect();
    
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivisions.min(4) {
        let mut midpoints: HashMap<(u32, u32), u32> = HashMap::default();
        
        let mut midpoint = |a: u32, b: u32, vertices: &mut Vec<Vec3>| -> u32 {
            let key = (a.min(b), a.max(b));
            *midpoints.entry(key).or_insert_with(|| {
                vertices.push(((vertices[a as usize] + vertices[b as usize]) * 0.5).normalize());
                vertices.len() as u32 - 1
            })
        };
        
        let mut next = Vec::with_capacity(faces.len() * 4);
        for [a, b, c] in faces {
            let ab = midpoint(a, b, &mut vertices);
            let bc = midpoint(b, c, &mut vertices);
            let ca = midpoint(c, a, &mut vertices);
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        
        faces = next;
    }
    (vertices, faces)
}

/// Mesh one star/whorl layer as four slab blades radiating from its centre.
fn mesh_star_arms(
    mut layer: ArmLayer,
    settings: &LowPolySettings,
    decoration: &LeafDecoration,
    mesh: &mut LowPolyMesh,
) {
    let params = &layer.params;
    if params.arm_length < 0.5 {
        return;
    }
    
    let frame = params.frame(&mut layer.rng);
    let segments = settings.arm_segments.max(1);
    let thickness = (params.thickness.max(1) as f32 * settings.arm_thickness_scale).max(0.05);
    let down = Vec3::NEG_Y * thickness;

    for (arm_dir, cross) in [
        (frame.arm_a, frame.cross_a),
        (-frame.arm_a, frame.cross_a),
        (frame.arm_b, frame.cross_b),
        (-frame.arm_b, frame.cross_b),
    ] {
        let sections: Vec<[Vec3; 4]> = (0..=segments)
            .map(|k| {
                let progress = k as f32 / segments as f32;
                let dist = params.arm_length * progress;
                let half_width = params.half_width(progress).max(settings.min_arm_half_width);
                let center = params.pos + arm_dir * dist + Vec3::Y * params.y_offset(dist);
                let left = cross * half_width;
                [
                    center + left,
                    center - left,
                    center - left + down,
                    center + left + down,
                ]
            })
            .collect();

        let mut pick = |quad: &[Vec3; 4]| {
            let centroid = (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25;
            decoration.get_voxel_id(
                &mut layer.rng,
                centroid,
                frame.bounds_min,
                frame.bounds_max,
                layer.iteration_percent,
            )
        };

        for pair in sections.windows(2) {
            let (near, far) = (pair[0], pair[1]);
            let faces = [
                ([near[0], near[1], far[1], far[0]], Vec3::Y),
                ([near[3], near[2], far[2], far[3]], Vec3::NEG_Y),
                ([near[0], near[3], far[3], far[0]], cross),
                ([near[1], near[2], far[2], far[1]], -cross),
            ];
            for (quad, outward) in faces {
                let id = pick(&quad);
                mesh.push_quad(quad, outward, id);
            }
        }
        
        let tip = sections[sections.len() - 1];
        let id = pick(&tip);
        
        mesh.push_quad(tip, arm_dir, id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icosphere_counts() {
        for (subdivisions, faces) in [(0, 20), (1, 80), (2, 320)] {
            let (v, f) = icosphere(subdivisions);
            assert_eq!(f.len(), faces);
            assert_eq!(v.len(), 2 + faces / 2);
        }
    }

    #[test]
    fn push_triangle_faces_outward() {
        let mut mesh = LowPolyMesh::default();
        mesh.push_triangle(Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::Y, VoxelId(0));
        assert!(mesh.normals[0].abs_diff_eq(Vec3::Y, 1e-6));
        let [a, b, c] = [mesh.positions[0], mesh.positions[1], mesh.positions[2]];
        assert!((b - a).cross(c - a).dot(Vec3::Y) > 0.0);
    }

    #[test]
    fn degenerate_triangle_dropped() {
        let mut mesh = LowPolyMesh::default();
        mesh.push_triangle(Vec3::ZERO, Vec3::X, Vec3::X * 2.0, Vec3::Y, VoxelId(0));
        assert!(mesh.is_empty());
    }
}
