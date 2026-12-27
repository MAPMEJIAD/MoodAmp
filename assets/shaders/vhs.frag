#version 330 core
in vec2 uv;
out vec4 frag;
uniform sampler2D source;
uniform int yard;
uniform float tick, aspect;
uniform vec3 stage, coal;
uniform vec2 cabinet, eyes;

float hash(vec2 p) {
    vec3 q = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    q += dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}

float pool(vec2 p, vec2 extent) {
    p /= extent;
    return exp(-dot(p,p));
}

// Anchors in the original courtyard, in 1024-wide reference coordinates.
float windowLight(vec2 p, vec2 centre, vec2 size, float angle, float phase){
    vec2 d=p-centre;
    d.y+=angle*d.x;
    vec2 edge=1.-smoothstep(size-1.,size+1.,abs(d));
    float panes=edge.x*edge.y*smoothstep(.35,1.3,abs(d.x));
    float lit=smoothstep(-.2,.32,sin(tick*.004+phase));
    return lit*(panes*.48+.14*pool(d,2.4*size));
}

float drizzle(vec2 p,float seed){
    p.x-=p.y*.115;
    p.y-=tick*seed;
    vec2 cell=floor(p/vec2(35.,56.));
    float r=hash(cell);
    vec2 d=mod(p,vec2(35.,56.))-vec2(3.+28.*r,10.+35.*hash(cell+7.));
    return smoothstep(.69,.94,r)*pool(d,vec2(.55,3.8));
}

vec3 courtyard() {
    // Crop to cover, preserving the sunset and a stretch of pavement.
    vec2 dims = vec2(textureSize(source,0));
    float cover = dims.x / (dims.y * aspect);
    vec2 size = min(vec2(1.),vec2(1./cover,cover));
    vec2 tex = vec2(uv.x,1.-uv.y)*size + (1.-size)*vec2(.5,.62);
    vec3 colour = texture(source,tex).rgb;
    vec2 q=tex*vec2(1024.,682.67);
    float t=.04*tick;
    float sun=.93+.07*sin(t*.71);
    vec3 honey=vec3(1.,.51,.17);
    colour*=vec3(1.055,1.012,.941);
    colour+=honey*sun*(.23*pool(q-vec2(329,310),vec2(123,63))+
                       .18*pool(q-vec2(329,310),vec2(204,4)));
    float lamp=.90+.04*sin(t*4.)+.06*sin(t*1.6);
    colour+=honey*.28*lamp*pool(q-vec2(563,111),vec2(20,18));
    if(q.y<380.){
        float windows=windowLight(q,vec2(99,183),vec2(11,14),-.25,.4)
                     +windowLight(q,vec2(219,121),vec2(6,11),-.29,3.7)
                     +windowLight(q,vec2(991,224),vec2(9,17),.36,5.1)
                     +windowLight(q,vec2(840,206),vec2(5,13),.44,2.6)
                     +windowLight(q,vec2(870,301),vec2(5,11),.26,1.8);
        colour+=honey*windows;
    }
    float ripple=.5+.5*sin(q.y*4.+t*2.7+sin(q.x*.1+t));
    colour+=honey*pool(q-vec2(304,507),vec2(78,13))*(.1+.23*ripple);
    float rain=.065+.048*sin(t*.23);
    colour+=vec3(1.,.89,.71)*rain*(drizzle(q,9.)+drizzle(q+154.,13.));
    // Contact shadows share the musician's projection, including the bench feet.
    vec2 p = (uv - .5 - .5*stage.yz)*vec2(aspect,1.)*stage.x;
    float shadow = .45*pool(p-vec2(.01,-.735),vec2(.69,.069));
    shadow += .58*pool(p-vec2(-.443,-.761),vec2(.137,.024));
    shadow += .58*pool(p-vec2(.226,-.772),vec2(.092,.020));
    shadow += .48*pool(p-vec2(-.479,-.714),vec2(.078,.018));
    shadow += .48*pool(p-vec2(.497,-.727),vec2(.078,.018));
    if (cabinet.y>0.) {
        vec2 foot = vec2(uv.x-cabinet.x,uv.y/aspect);
        shadow += .63*pool(foot,cabinet.y*vec2(.96,.063));
    }
    return colour * (1.-min(shadow,.87));
}

const vec3 weights = vec3(.299,.587,.114);
vec3 sampleTape(vec2 p) {
    return texture(source,clamp(p,vec2(.0006),vec2(.9994))).rgb;
}

vec3 tape() {
    vec2 resolution = vec2(textureSize(source,0));
    float lines = 576.;
    float row = floor(uv.y*lines);
    float lineNoise = hash(vec2(row,tick))-.5;
    float field = hash(vec2(tick,47.))-.5;
    float tracking = exp(-abs(uv.y-fract(.002*tick)) * 118.);
    float drift = .11*sin(uv.y*45.+tick*.19) + .21*field +
                  lineNoise*(.44+1.4*tracking);
    vec2 p = uv+vec2(drift/resolution.x,0.);
    vec2 dx = vec2(max(1./resolution.x, .85/(aspect*lines)),0.);
    vec3 centre = sampleTape(p);
    vec3 left = sampleTape(p-dx);
    vec3 right = sampleTape(p+dx);
    // Luma keeps fine edges while colour bleeds horizontally along the tape.
    vec3 detail = centre*.68 + (left+right)*.16;
    vec3 chroma = .38*detail + .24*left + .21*sampleTape(p-2.6*dx)
                + .12*sampleTape(p+2.25*dx) + .05*sampleTape(p-5.*dx);
    float luma = dot(detail,weights);
    vec3 rgb = vec3(luma) + (chroma-dot(chroma,weights))*.91;
    rgb.rb += vec2(left.r-right.r, right.b-left.b)*.075;
    // Faded blacks, dusty pink highlights and a slightly cooler shadow tint.
    rgb = rgb*vec3(.895,.84,.86) + vec3(.064,.063,.078);
    rgb += vec3(.052,-.026,.061)*smoothstep(.42,.91,luma);
    float grain = hash(floor(p*resolution) + vec2(183.,17.)*mod(tick,89.))-.5;
    float streak = hash(vec2(floor(p.x*125.),row)+vec2(0.,tick))-.5;
    float scan = cos(6.283185*uv.y*min(lines,resolution.y*.46));
    rgb += grain*.062 + lineNoise*.021 + streak*.022 + scan*.009 + field*.006;
    rgb += tracking*(.009+.028*lineNoise);
    vec2 gaze=(uv-eyes)*vec2(aspect,1.);
    float focus=pool(gaze,vec2(.036,.015));
    if(focus>.01){
        vec2 dy=vec2(0.,1.5/resolution.y);
        vec3 local=.25*(left+right+sampleTape(p+dy)+sampleTape(p-dy));
        rgb=mix(rgb,centre+.61*(centre-local)+.022,.82*focus);
    }
    vec2 d=(uv-coal.xy)*vec2(aspect,1.);
    rgb+=vec3(1.,.29,.035)*coal.z*pool(d,vec2(.004));
    if(d.y>0. && d.y<.14 && abs(d.x)<.11){
        float h=d.y/.14;
        float driftX=h*(-.049+.018*sin(9.*h-tick*.048)+.009*sin(18.*h-tick*.066));
        float w=.0013+.008*h;
        float smoke=exp(-pow(abs(d.x-driftX)/w,2.))*(1.-h)*smoothstep(0.,.11,h);
        rgb+=vec3(.17,.148,.135)*smoke*(.78+.22*sin(tick*.073-13.*h));
    }
    vec2 edge = 2.*uv-1.;
    return rgb * (1.-.085*dot(edge,edge));
}

void main() {
    frag = vec4(yard != 0 ? courtyard() : tape(),1.);
}
