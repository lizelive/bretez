
type VertexId = string;
type LineId = string;
type PolygonId = string;

interface Data {
    id: string;
}

interface GeoCords {
    northing: number;
    easting: number;
    accuracy: number;
}

interface Alitude {
    altitude: number;
    accuracy: number;
}



type PolygonWall = "wall";
type PolygonRoof = "roof";
type PolygonDoor = "door";
type PolygonWindow = "window";

type PolygonClass = PolygonWall | PolygonRoof | PolygonDoor | PolygonWindow;



interface Parallel extends Data {
    parallel: LineId[];
}

interface Perpendicular extends Data {
    perpendicular: LineId[];
}

interface Vertex {
    type: "vertex";
    id : VertexId;
    u: number;
    v: number;
    cords? : GeoCords;
    altitude? : Alitude;
}

type LineVertical = "vertical";
type LineHorizontal = "horizontal";
type LineDirection = LineVertical | LineHorizontal;

interface Line {
    type: "line";
    id : LineId;
    line: VertexId[];
    direction?: LineDirection;
}

interface Polygon  {
    type: "polygon";
    id : PolygonId;
    // list of lines that make up the polygon
    polygon: LineId[];
    class: PolygonClass;
}


type DataType = Polygon | Line | Vertex | Parallel | Perpendicular;


