#version 330 core
in vec3 P, N;
in vec2 uv;
uniform sampler2D diffuse;
uniform vec4 expression;
uniform vec3 tint;
uniform float rimLight;
uniform vec2 wash;
uniform int textured;
uniform int kind;
out vec4 frag;
void main(){
    vec4 c=textured==1 ? texture(diffuse,uv) : vec4(tint,1.);
    if(c.a<.32) discard;
    vec3 n=normalize(N);
    vec3 v=normalize(vec3(.12,-1.,.08));
    vec3 l=normalize(vec3(-.44,-.72,.72));
    float light=max(dot(n,l),0.);
    float edge=pow(1.-abs(dot(n,v)),3.);
    // Rouge uses slot 17. The original hairstyle spans all five hair slots.
    bool hair=kind==3 || (kind>=17 && kind<=20);
    if(hair){
        // Keep the texture's strand detail and let the stage supply the red rim.
        float strand=dot(c.rgb,vec3(.48,.31,.21));
        c.rgb=vec3(.015,.012,.021)+vec3(.117,.109,.137)*strand*strand;
    }
    vec3 rgb=c.rgb*(.64+.43*light);
    if(kind>=10 && kind<=16) rgb=c.rgb*(.89+.14*light);
    else {
        float gloss=kind>=22 ? .58 : (kind==21?.15:.045);
        rgb+=gloss*pow(max(dot(n,normalize(l+v)),0.),36.);
        rgb+=vec3(.20,.045,.056)*edge*max(0.,-.8*n.x+.5*n.z);
    }
    if(hair){
        float glint=pow(max(dot(n,normalize(l+v)),0.),14.);
        rgb+=vec3(.060,.062,.078)*glint*(.38+5.*c.r);
    }
    if(kind==14) rgb=mix(rgb,vec3(.98,.86,.79),smoothstep(.15,.80,expression.z));
    if(kind==23){
        float coat=.39+.40*light+.16*clamp((P.z-.8)*2.,0.,1.);
        // Tinted clear coat. The broad softbox reflection follows the
        // surface normal, the darker edge stays in the guitar's bind space.
        vec3 reflection=reflect(-v,n);
        float band=reflection.z+.38*reflection.x+.48*(P.z-P.x)-.58;
        float strip=1.-smoothstep(.015,.22,abs(band));
        float cherry=smoothstep(.81,1.18,P.z-.34*(P.x+.12));
        rgb=mix(vec3(.48,.008,.040),vec3(.95,.020,.071),cherry)*coat;
        rgb+=vec3(.18,.072,.088)*strip+vec3(.4,.27,.25)*pow(max(dot(n,normalize(l+v)),0.),90.);
        rgb+=vec3(.16,.055,.05)*edge;
    }
    if(kind==22 || kind==24 || kind==26){
        float shine=.25+.7*smoothstep(-.64,.52,reflect(-v,n).z);
        float bevel=pow(abs(dot(n,normalize(vec3(.56,-.56,.85)))),12.);
        rgb=rgb*.64+vec3(.21,.225,.245)*shine+vec3(.21,.18,.16)*bevel;
    }
    if(kind==1){
        float floorLight=1.-.72*smoothstep(.22,.7,length(P.xy));
        float boot=length((P.xy-vec2(-.23,.25))*vec2(6.,8.));
        float shadow=smoothstep(.55,1.16,boot)*smoothstep(.15,.43,length(P.xy-vec2(.36,-.26)));
        rgb=vec3(.36,.055,.084)*floorLight*(.42+.58*shadow)*(.45+.55*max(n.z,0.));
    }
    if(kind==40){
        float x=abs(uv.x), y=uv.y;
        rgb=vec3(.11,.092,.10)*(.86+.24*cos(x*3.14));
        if(abs(x-.83)<.05 && fract(y*145.)<.68) rgb=vec3(.63,.08,.105);
        float buckle=max(x,abs(y-.303)/.013);
        float pin=length(vec2(x,(y-.017)/.017));
        if((buckle<.99 && (x>.78 || buckle>.72)) || pin<.49)
            rgb=vec3(.83,.82,.84)*(.71+.28*cos(180.*y+x));
    }
    float rim = pow(1.-abs(dot(n,v)),2.) * (.5+.5*abs(n.x));
    rgb += rimLight * vec3(.56,.042,.066) * rim;
    if(wash.x>0.){
        vec3 key=normalize(vec3(.56,-.56,.85));
        float facing=max(0., dot(n,key));
        vec3 ice=vec3(.64,.82,1.);
        vec3 dark=rgb*vec3(.29,.25,.38)+ice*(.16*facing+.23*rim);
        if(kind!=1) dark+=vec3(.37,.013,.028)*edge;
        else dark=rgb*vec3(.52,.36,.47);
        vec3 lit=rgb*(.92+.23*facing)+ice*(.16*facing+.26*rim);
        rgb=mix(rgb,mix(dark,lit,wash.y),wash.x);
    }
    // Match Charlie's skin to the red stage fill, including closed eyelids.
    float skin = (kind==2 || kind==13) ? 1. :
                 (kind==14 ? smoothstep(.15,.80,expression.z) : 0.);
    if(skin>0.){
        vec3 tone=rgb*vec3(.88,.745,.79);
        // Roll off the brightest spots after the concert wash.
        vec3 peak=max(tone-.78,vec3(0.));
        tone=min(tone,vec3(.78))+peak/(1.+5.*peak);
        rgb=mix(rgb,tone,skin);
    }
    frag=vec4(rgb,1.);
}
