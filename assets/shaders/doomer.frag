#version 330 core
in vec3 N,P;
in vec2 uv;
uniform int kind, textured;
uniform vec3 tint;
uniform sampler2D diffuse;
uniform vec4 expression;
uniform vec3 ember,eyeA,eyeB;

// Advected threads inside the camera-facing ribbon.
float thread(float x, float width){
    float d=x/width;
    return exp(-d*d);
}
vec4 smoke(vec2 p,float t){
    float h=p.y;
    float phase=h*21.-t*4.15;
    float wave=.46*sin(phase)+.23*sin(2.42*phase+2.*h)+.18*cos(9.*h+t*1.7);
    float w=.087+.157*h;
    float d=p.x-wave*h*.61;
    float swirl=.31*h*sin(phase*1.7+.66*t);
    float a=thread(d,w)*.58+thread(d+swirl,w*.56)*.33+thread(d-swirl,w*1.84)*.19;
    a*=.27*(1.-smoothstep(.10,.99,h))*smoothstep(0.,.034,h);
    a*=.87+.13*sin(phase*.67+6.*p.x);
    return vec4(.79,.845,.89,a);
}

float eyelid(vec3 eye){
    vec3 dp=P-eye;
    vec2 delta=vec2(dp.x,dp.z-.15*dp.x);
    return (1.-smoothstep(.010,.021,abs(delta.x)))*
           (1.-smoothstep(.002,.009,abs(delta.y)))*(1.-smoothstep(.012,.036,abs(dp.y)));
}
out vec4 frag;
void main(){
    if(kind==10){
        float r=length(vec2(uv.x,2.*uv.y-1.));
        float a=expression.y;
        float core=(1.-smoothstep(.11,.18,r))*(.77+.21*a);
        float halo=exp(-r*r*5.)*(.09+.22*a);
        frag=vec4(1.,.15+.41*a,.028+.08*a,max(core,halo));
        return;
    }
    if(kind==11){
        frag=smoke(uv,expression.x);
        return;
    }
    vec3 n=normalize(N);
    vec2 coord=uv;
    if(kind==1 && expression.w>.5){
        float eye=max(eyelid(eyeA),eyelid(eyeB));
        // Map a sub-millimetre gaze change onto the scan's existing UVs.
        vec2 a=dFdx(P.xz), b=dFdy(P.xz);
        vec2 u=dFdx(uv), v=dFdy(uv);
        float det=a.x*b.y-a.y*b.x;
        vec2 shift=vec2(-.0009*expression.z,.00165*expression.z-.0004);
        if(eye>0. && abs(det)>1.e-9){
            coord+=eye*((shift.x*b.y-shift.y*b.x)*u+(shift.y*a.x-shift.x*a.y)*v)/det;
        }
    }
    vec3 base=textured==1 ? texture(diffuse,coord).rgb : tint;
    if(kind==3) base*=.91+.09*sin(P.z*532.+P.y*375.+3.*sin(P.x*5.));
    float l=max(0.,dot(n,normalize(vec3(-.25,-.6,.9))));
    float rim=pow(1.-abs(dot(n,normalize(vec3(.39,-.92,.1)))),3.);
    vec3 col=base*(.64+.43*l);
    if(kind==1){
        float region=floor(.5*uv.x);
        float lum=dot(base,vec3(.30,.58,.12));
        float value=region<1.5 ? lum*.23 : (region<2.5 ? lum*.58 : lum*.51);
        if(region>.5) col=vec3(.92,.95,1.05)*value*(.57+.61*l);
        else col*=1.07;
        if(expression.w>.5){
            float d=distance(P,ember);
            col=mix(col,vec3(.18,.12,.10),1.-smoothstep(.005,.009,d));
            col=mix(col,vec3(.84,.24,.055)*(.8+expression.y),1.-smoothstep(.0028,.006,d));
        }
        if(P.z<.16 && base.g>base.r*1.1) col=vec3(lum*.49);
    }
    if(kind==6){
        float dist = length((P.xy-vec2(0.,-.02))*vec2(3.2,4.0));
        float shade = exp(-dist*dist)*smoothstep(.34,.44,P.z);
        col *= (1.-.78*shade)*.92;
    }
    if(kind==7){
        col=vec3(dot(base,vec3(.30,.58,.12)))*vec3(.48,.49,.54)*(.6+.65*l);
    }
    if(kind==8 || kind==9){
        col *= (.52+.71*l);
        if(expression.w>.5){
            vec3 lap=(P-vec3(-.21,-.3,.63))/vec3(.13,.077,.065);
            col*=1.-.57*exp(-dot(lap,lap));
        }
    }
    if(kind==2){
        float gloss=pow(max(0.,dot(n,normalize(vec3(.32,-.92,.31)))),45.);
        col+=vec3(.11,.105,.10)*gloss;
        // Damp the light on the pickups under the picking hand.
        vec2 delta=(P.xz-(expression.w>.5 ? vec2(-.13,.784) : vec2(-.076,.838)))/vec2(.09,.068);
        col*=1.-.25*exp(-dot(delta,delta));
    }
    if(kind==3){
        float shadow=exp(-6.*P.x*P.x);
        col*=1.-shadow*(.27+.32*exp(-15.*abs(P.z-.47)));
    }
    if(kind==4){
        col=base*(.67+.40*l)*vec3(1.,.98,1.04);
        if(P.z>1.17) col*=.68+.26*smoothstep(1.235,1.34,P.z);
        col+=vec3(.04,.023,.02)*pow(max(0.,dot(n,normalize(vec3(.12,-.88,.5)))),10.);
    }
    if(kind==12){
        // Soft jaw shadow and slight sternomastoid relief on the neck.
        float side = abs(P.x) - .025-.30*(P.z-1.144);
        float relief = .08*exp(-side*side/.0001);
        float shade = .77-.27*smoothstep(1.145,1.227,P.z);
        col=base*vec3(1.,.93,.91)*shade*(.69+.38*l+relief);
    }
    if(kind==5){
        col=base*(.56+.61*l);
        col+=vec3(.045)*pow(max(0.,dot(n,normalize(vec3(.12,-.88,.5)))),12.);
    }
    if(kind==0 || kind==5){
        float shade=exp(-pow(abs(P.z-.83)/.168,2.))*exp(-pow(abs(P.x+.12)/.27,2.));
        col*=1.-.42*shade*smoothstep(-.345,-.25,P.y);
        float weave=fract(sin(dot(floor(P.xy*1400.+P.z*850.),vec2(57.,113.)))*4375.);
        col*=.94+.12*weave;
    }
    col+=vec3(.27,.045,.04)*rim*max(0.,n.x+.6*n.z);
    col+=vec3(.105,.092,.13)*rim*max(0.,-n.x);
    frag=vec4(col,1.);
}
