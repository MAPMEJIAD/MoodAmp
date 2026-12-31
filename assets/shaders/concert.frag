#version 330 core
in vec2 uv;
out vec4 frag;
uniform sampler2D atlas;
uniform sampler2D drummer;
uniform sampler2D bassist;
uniform bool showBass;
uniform vec2 bassFrame;
uniform vec2 bassStance;
uniform vec4 scene;
uniform vec2 wash;

float hash(vec2 p){
    vec3 q=fract(vec3(p.xyx)*vec3(.1031,.103,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float noise(vec2 p){
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
               mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
vec3 art(float x,float y){
    return textureLod(atlas,vec2(x/1672.,y/941.),0.).rgb;
}
float beam(vec2 p,vec2 origin,float slope){
    vec2 d=p-origin;
    float radius=9.+max(d.y,0.)*.18;
    float offset=d.x-slope*d.y;
    // Outside two radii the shaft is below one display level.
    if(d.y<=-5. || d.y>=690. || abs(offset)>2.25*radius) return 0.;
    float x=offset/radius;
    return exp(-x*x*1.7)*smoothstep(-5.,14.,d.y)*(1.-smoothstep(20.,690.,d.y));
}
void spotlight(inout vec3 col, vec2 p, vec2 origin, float slope, vec3 tint,
               float phase, float power, float mist){
    vec2 d=p-origin;
    if(d.y>=690. || d.y<=-170. ||
       (abs(d.x)>170. && abs(d.x-slope*d.y)>2.25*(9.+max(d.y,0.)*.18))) return;
    float t=scene.x;
    // Independent, smooth lamp fluctuations. The kick drives a shared accent.
    float pulse=.5+.32*sin(t*5.1+phase)+.18*sin(t*8.9-phase*1.7);
    float level=.32+.63*pulse+scene.z*(.45+.34*pulse);
    if(abs(d.x)<170. && abs(d.y)<170.){
        float r2=dot(d,d);
        // Dim the photographed LEDs along with their corresponding shaft.
        col*=1.-(1.-min(level,1.))*.84*exp(-r2/800.);
        col+=tint*level*level*(.35*exp(-r2/1050.)+.14*exp(-r2/5450.));
    }
    col+=tint*power*level*beam(p,origin,slope)*(.45+mist);
}
void main(){
    float t=scene.x, hit=scene.z, heavy=scene.w;
    vec2 p=vec2(uv.x,1.-uv.y)*vec2(1672.,941.);
    float x=p.x, y=p.y;
    vec3 col=art(x,y);
    col*=1.+(.17*heavy+.32*hit)*smoothstep(.2,.85,col.r);

    // Keep the kit on the riser as the window changes shape. The contact
    // line is measured in the transparent Blender render, including its margins.
    vec2 size=vec2(textureSize(drummer,0));
    float height=min(350.,590.*scene.y*size.y/size.x*941./1672.);
    float width=height*size.x/size.y*1672./(941.*scene.y);
    vec2 kit=(p-vec2(811.,521.))/vec2(width,height);
    vec2 contact=kit*vec2(2.7,45.);
    col*=1.-.85*exp(-dot(contact,contact));
    vec2 st=kit+vec2(.5,.888);
    if(all(greaterThanEqual(st,vec2(0.))) && all(lessThanEqual(st,vec2(1.)))){
        vec4 band=texture(drummer,vec2(st.x,1.-st.y));
        vec3 light=vec3(.86,.80,.85)+hit*vec3(.28,.22,.21)+.09*heavy;
        col=col*(1.-band.a)+band.rgb*light;
    }
    // Scarlet between the riser and Charlie.
    if(showBass){
        float bassHeight=bassFrame.y*941.;
        vec2 bassSize=bassHeight*vec2(.8*1672./(941.*scene.y),1.);
        // Keep the headstock clear of the drummer on narrower displays.
        float centerX=min(455.,740.-.56*bassSize.x);
        vec2 bass=(p-vec2(centerX,bassFrame.x*941.))/bassSize;
        vec2 shadow=(bass+vec2(.068,0.))*vec2(2.6,26.);
        vec2 boots=(bass.x+.068+vec2(1.,-1.)*(.059+.089*bassStance))*14.;
        float contact=min(boots.x*boots.x,boots.y*boots.y)+4900.*bass.y*bass.y;
        col*=1.-.55*exp(-dot(shadow,shadow))-.42*exp(-contact);
        vec2 player=vec2(bass.x*(.8/.92),bass.y)+vec2(.5,.97);
        if(all(greaterThanEqual(player,vec2(0.))) && all(lessThanEqual(player,vec2(1.)))){
            vec4 solo=texture(bassist,vec2(player.x,1.-player.y));
            vec3 light=vec3(.95,.83,.88)+hit*vec3(.28,.22,.21)+.09*heavy;
            col=col*(1.-solo.a)+solo.rgb*light;
        }
    }
    vec2 fog=vec2(x*.006-t*.19,y*.018+.18*sin(t*.7+x*.009));
    float mist=noise(fog)*.55+noise(fog*2.6+vec2(t*.24,.0))*.3+noise(fog*6.1)*.15;
    float haze=exp(-pow(abs(y-647.)/119.,2.))*smoothstep(.26,.83,mist);
    col+=vec3(.31,.12,.16)*haze;
    // Warm glow around the feet of the trusses and the riser.
    col+=vec3(.17,.009,.012)*exp(-abs(y-653.)*.035)*(.35+mist)*(.8+hit);
    float swing=.29*sin(t*.42)+.12*sin(t*.77);
    vec3 ruby=vec3(.83,.026,.047), ivory=vec3(.59,.48,.43);
    float power=.52+.42*heavy;
    vec2 rig=vec2(x,y);
    if(y<754.){
        spotlight(col,rig,vec2(328,58),.4+swing,ruby,0.,power,mist);
        spotlight(col,rig,vec2(1497,55),-.41-swing,ruby,2.6,power,mist);
        spotlight(col,rig,vec2(817,24),-.09+.5*sin(t*.5),ruby,4.1,power,mist);
        spotlight(col,rig,vec2(911,62),.34-swing,ruby,1.7,power*.6,mist);
        spotlight(col,rig,vec2(418,17),.64-swing,ivory,3.4,.5,mist);
        spotlight(col,rig,vec2(1401,19),-.69+swing,ivory,.7,.5,mist);
        spotlight(col,rig,vec2(1025,62),-.54+.5*swing,ivory,5.1,.28,mist);
        spotlight(col,rig,vec2(1318,63),.32+.5*swing,ivory,2.1,.28,mist);
    }
    if(wash.x>0.){
        // The lamps cut through the haze as the overhead house lights fall away.
        vec3 dark=col*vec3(.205,.19,.33)+vec3(.015,.019,.055)*mist;
        dark.r+=.16*col.r*col.r;
        float back=beam(rig,vec2(418,17),.59-swing)+beam(rig,vec2(1401,19),-.58+swing);
        float front=beam(rig,vec2(1025,62),.32)+beam(rig,vec2(911,62),-.7);
        vec3 ice=vec3(.68,.84,1.);
        vec3 lit=col*vec3(.98,1.03,1.13)+ice*(.09+.36*back+.33*front)*(.37+mist);
        lit+=ice*.14*smoothstep(720.,935.,y)*noise(vec2(x*.02,y*.6));
        col=mix(col,mix(dark,lit,wash.y),wash.x);
    }
    frag=vec4(col,1.);
}
