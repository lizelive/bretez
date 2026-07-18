# Sources

This project is designed to combine several maps.

referance 


numeric types
```rust

pub struct I32F8(i32); 


/// in order to have same percesion we need 
/// Log[2, Entity["Planet", "Earth"][EntityProperty["Planet", "EquatorialCircumference"]]/Quantity[1/256, "Meters"]]
/// 33.25 bits
/// f64 has 52 bits of percesion

pub struct I64F53(i32); 


/// can fit the entire earth much acurate
pub struct I64F48(i64); 

pub struct U8F8(u8); 

pub struct F8E5M2(u8);


pub U8F8Vec3Compressed


/// a compress quantized rotation
/// it's hashable and exact.
pub struct Rotation(u32);

```


vectors and stuff
```rust
pub struct I32F8Vec3(i32);
```


```rust
pub struct ImageRef(u32);

pub struct ImageCord {
    pub x : I32F8,
    pub y : I32F8,
}

pub struct ImagePoint {
    pub image : ImageRef,
    pub point : ImageCord,
}

pub type ECEF {
    pub x : I32F8,
    pub y : I32F8,
    pub z : I32F8,
};


pub Espg4326 : {
    pub latitude : 
    pub longitude : 
}

pub struct Tolerance<T> {
    pub value : T
    pub error : F8E5M2,
}

pub struct BlockId(NonZeroU16);
pub struct PointId(NonZeroU32);
pub struct LineId(NonZeroU32);

pub enum FeatureType {
    Point,
    Line,
    Face,
    Door
}


pub struct FeatureId {
    /// points only interact with other points in their block
    pub block : Option<BlockId>,
    pub point : PointId,
}




pub struct Point {
    pub id : PointId,
    pub ecef : Option<Tolerance<ECEF>>,
    pub turgot : Option<Tolerance<ImageCord>>,
    pub verniquet : Option<Tolerance<ImageCord>>,
    
    /// altitude of the point
    pub altitude: Option<I32F8>,
}

pub struct PointInLine {
    pub point : PointId,
    pub line : LineId,
}

pub struct PointInLine {
    pub point : PointId,
    pub line : LineId,
}

```

image : ImagePoint

