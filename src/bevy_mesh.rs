//! Convert a [`LowPolyMesh`] into a bevy [`Mesh`].
use bevy::{
    asset::RenderAssetUsages,
    color::{Color, ColorToComponents, LinearRgba},
    mesh::{Mesh, PrimitiveTopology},
};

use crate::{mesh::LowPolyMesh, voxel::VoxelId};

impl LowPolyMesh {
    /// Build a flat-shaded bevy [`Mesh`], colouring each vertex via `color`.
    ///
    /// Render it with a white [`StandardMaterial`](bevy::pbr::StandardMaterial):
    /// bevy multiplies `base_color` by the vertex colours.
    pub fn to_bevy_mesh(&self, mut color: impl FnMut(VoxelId) -> Color) -> Mesh {
        let positions: Vec<[f32; 3]> = self.positions.iter().map(|p| p.to_array()).collect();
        let normals: Vec<[f32; 3]> = self.normals.iter().map(|n| n.to_array()).collect();
        let colors: Vec<[f32; 4]> = self
            .voxel_ids
            .iter()
            .map(|id| LinearRgba::from(color(*id)).to_f32_array())
            .collect();
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    }
}
