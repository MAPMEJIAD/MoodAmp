#version 330 core
in vec2 uv;
out vec4 frag;
uniform sampler2D atlas;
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
    float x=(d.x-slope*d.y)/(9.+max(d.y,0.)*.18);
    return exp(-x*x*1.7)*smoothstep(-5.,14.,d.y)*(1.-smoothstep(20.,690.,d.y));
}
void spotlight(inout vec3 col, vec2 p, vec2 origin, float slope, vec3 tint,
               float phase, float power, float mist){
    float t=scene.x;
    // Independent, smooth lamp fluctuations. The kick drives a shared accent.
    float pulse=.5+.32*sin(t*5.1+phase)+.18*sin(t*8.9-phase*1.7);
    float level=.32+.63*pulse+scene.z*(.45+.34*pulse);
    vec2 d=p-origin;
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
    // Preserve the rose window and drums on taller displays.
    float scale=clamp(scene.y/(16./9.),.70,1.2);
    if(y>299.) y=299.+(y-299.)*mix(1./scale,1.,smoothstep(410.,710.,y));
    else y=299.+(y-299.)*mix(1.,1./scale,smoothstep(30.,265.,y));
    y=max(y,0.);
    // Reuse the unoccupied architecture, drum riser and side towers
    // as separate stage pieces. Reserve a black drape behind the player.
    vec3 drape=vec3(.08,.033,.055)*(.78+.25*sin(x*.043)+.12*sin(x*.083));
    float wy=y;
    if(y>337.) wy=337.+66.*(1.-exp(-(y-337.)/66.));
    vec3 wall=art(min(x,997.),mix(wy,min(y,405.),smoothstep(526.,626.,x)));
    wall*=1.+(.17*heavy+.32*hit)*smoothstep(.2,.85,wall.r);
    vec3 col=mix(wall,drape,max(smoothstep(961.,998.,x),mix(smoothstep(345.,538.,y),smoothstep(385.,405.,y),smoothstep(515.,626.,x))));
    if(x>995. && y<110.){
        vec3 rig=art(x,min(y,85.));
        col=mix(col,rig,smoothstep(995.,1010.,x)*(1.-smoothstep(44.,85.,y)));
    }
    col+=vec3(.105,.019,.029)*exp(-abs(y-443.)*.016);
    float side=min(x,1672.-x);
    vec3 tower=art(min(side,230.),min(y,410.));
    if(y>405.) tower=art(min(side,230.),195.+abs(mod(y-405.,420.)-210.));
    col=mix(col,tower,(1.-smoothstep(148.,222.,side))*(1.-smoothstep(647.,703.,y)));
    float dx=abs(x-811.);
    // Mirror the right kick drum below the cymbals.
    if(dx<190. && y>358. && y<520.){
        vec3 drums=art(818.+dx,y);
        col=mix(col,drums,smoothstep(358.,404.,y)*(1.-smoothstep(155.,188.,dx)));
    }
    if(y>=516. && y<720.){
        float panel=abs(mod(x-920.+97.,194.)-97.);
        vec3 riser=art(920.+panel,y);
        col=mix(col,riser,(1.-smoothstep(294.,360.,dx))*smoothstep(516.,523.,y));
    }
    // Reflections broken up by the grain of the stage boards.
    if(y>669.){
        float grain=noise(vec2(x*.027,y*.6))+.3*hash(floor(p));
        float r=sin(.009*x+.29*grain);
        vec3 floorCol=vec3(.074,.041,.06)+vec3(.63,.052,.092)*pow(abs(r),12.)*grain*(.64+.32*hit);
        float patchX=818.+abs(mod(x-916.+151.,302.)-151.);
        vec3 boards=art(patchX,clamp(y,719.,938.));
        floorCol=mix(floorCol,boards,.63*smoothstep(717.,748.,y));
        floorCol*=.37+.63*smoothstep(.0,.07,fract((y-663.)/53.));
        col=mix(col,floorCol,smoothstep(669.,711.,y));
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
    spotlight(col,rig,vec2(328,58),.4+swing,ruby,0.,power,mist);
    spotlight(col,rig,vec2(1497,55),-.41-swing,ruby,2.6,power,mist);
    spotlight(col,rig,vec2(817,24),-.09+.5*sin(t*.5),ruby,4.1,power,mist);
    spotlight(col,rig,vec2(911,62),.34-swing,ruby,1.7,power*.6,mist);
    spotlight(col,rig,vec2(418,17),.64-swing,ivory,3.4,.5,mist);
    spotlight(col,rig,vec2(1401,19),-.69+swing,ivory,.7,.5,mist);
    spotlight(col,rig,vec2(1025,62),-.54+.5*swing,ivory,5.1,.28,mist);
    spotlight(col,rig,vec2(1318,63),.32+.5*swing,ivory,2.1,.28,mist);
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
